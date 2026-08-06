"""Fast contracts for the Stage 12 C++ evaluation driver."""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import subprocess
from pathlib import Path

import pytest

from competition import arena_attestation as AA
from competition import action_trace as AT
from competition.submission_fidelity import HarnessConfig
from competition.subprocess_evaluation import ProcessGameResult
from scripts import stage12_cpp_evaluate as C
from training import final_evaluation as E


@pytest.fixture(autouse=True)
def _stub_actor_export_parser(monkeypatch):
    """Keep driver contracts fast; actor-export parsing has dedicated tests."""

    monkeypatch.setattr(C, "actor_export_sha256", C.file_sha256)


def _manifest() -> E.HeldOutManifest:
    return E.HeldOutManifest(
        "stage12-cpp-v1",
        (
            E.BoardCase(900, 18, 19),
            E.BoardCase(901, 21, 18),
        ),
    )


def _opponents() -> tuple[E.OpponentSpec, ...]:
    return (
        E.OpponentSpec("expander", E.CATEGORY_BUNDLED),
        E.OpponentSpec("latest", E.CATEGORY_LATEST),
        E.OpponentSpec("protected", E.CATEGORY_PROTECTED),
        E.OpponentSpec("exploiter", E.CATEGORY_EXPLOITER),
        E.OpponentSpec("hard", E.CATEGORY_HARD),
        E.OpponentSpec(E.ABLATION_NO_BUILD, E.CATEGORY_ABLATION),
        E.OpponentSpec(E.ABLATION_NO_TACTICAL, E.CATEGORY_ABLATION),
        E.OpponentSpec(E.ABLATION_NO_ENSEMBLE, E.CATEGORY_ABLATION),
    )


def _config(**overrides) -> E.EvaluationConfig:
    values = {
        "candidate_id": "candidate",
        "opponents": _opponents(),
        "minimum_baseline_ids": ("expander", "latest"),
        "minimum_independent_boards": 2,
        "minimum_cpp_board_pairs": 2,
        "bootstrap_resamples": 5,
    }
    values.update(overrides)
    return E.EvaluationConfig(**values)


def _arena_runtime() -> dict:
    limit = 2 * 1024 * 1024 * 1024
    return AA.ArenaRuntimeAttestation(
        process_id=123,
        affinity=AA.AffinityEvidence(True, (0,), None),
        memory=AA.MemoryEvidence(
            True,
            2,
            "/sys/fs/cgroup/memory.max",
            str(limit),
            limit,
            None,
            None,
            limit,
            None,
        ),
        network=AA.NetworkEvidence(
            True, (AA.NetworkInterfaceProbe(1, "lo", 772),), None
        ),
        accelerators=AA.AcceleratorEvidence(
            True, AA.ACCELERATOR_DEVICE_PATTERNS, (), None
        ),
    ).to_dict()


def _run_sh(tmp_path: Path, name: str) -> Path:
    directory = tmp_path / name
    directory.mkdir(parents=True)
    run_sh = directory / "run.sh"
    run_sh.write_text("#!/usr/bin/env bash\nexit 0\n", encoding="utf-8")
    run_sh.chmod(0o755)
    return run_sh


def _references(tmp_path: Path) -> dict[str, C.AgentInput]:
    references = {}
    for reference_id, members in C.BUNDLED_REFERENCE_MEMBERS.items():
        root = tmp_path / reference_id
        for relative_path in members:
            path = root / relative_path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(
                f"fixture:{reference_id}:{relative_path}".encode("ascii")
            )
            if relative_path in C._REFERENCE_EXECUTABLE_MEMBERS:
                path.chmod(0o755)
        references[reference_id] = C.AgentInput(
            reference_id, root / "run.sh", {}
        )
    return references


def _populate_submission(run_sh: Path, weights: Path) -> None:
    for name in C.PRODUCTION_ALLOWLIST:
        if name in {"run.sh", "weights.bin"}:
            continue
        path = run_sh.parent / name
        path.write_bytes(f"fixture:{name}".encode("ascii"))
        path.chmod(0o755 if name in C.SCRIPT_MEMBERS else 0o644)
    weights.chmod(0o644)


def _eligible_execution(candidate: C.AgentInput, *, version="g++ 12.2.0"):
    compatible = C._arena_compiler_eligible(version)
    return {
        "method": C.CLEAN_BUILD_METHOD,
        "passed": True,
        "content_manifest_sha256": candidate.submission_content[
            "content_manifest_sha256"
        ],
        "arena_compiler_eligible": compatible,
        "compiler": {
            "requested": "g++",
            "path": "/fixture/g++",
            "sha256": "d" * 64,
            "version": version,
            "arena_compatible": compatible,
        },
        "build": {
            "command": ["./build.sh"],
            "returncode": 0,
            "stdout_sha256": "0" * 64,
            "stderr_sha256": "0" * 64,
        },
        "agent": {"sha256": "e" * 64, "nbytes": 123, "mode": "0755"},
    }


def _agents(
    tmp_path: Path,
    config: E.EvaluationConfig,
    *,
    trained: bool = True,
    ensemble: int = 8,
):
    candidate_run = _run_sh(tmp_path, "candidate")
    weights = candidate_run.parent / "weights.bin"
    weights.write_bytes(b"authenticated-test-export")
    _populate_submission(candidate_run, weights)
    if trained:
        checkpoint = candidate_run.parent / "champion.checkpoint"
        checkpoint.write_bytes(b"authenticated-test-checkpoint")
        actor_source = C.ActorSourceProvenance(
            "checkpoint_verified",
            C.file_sha256(weights),
            source_path=os.fspath(checkpoint),
            source_sha256=C.file_sha256(checkpoint),
            update_step=1,
            environment_steps=16,
        )
    else:
        actor_source = C.ActorSourceProvenance(
            "unverified", C.file_sha256(weights)
        )
    candidate = C.AgentInput(
        "candidate",
        candidate_run,
        {},
        weights,
        ensemble,
        actor_source,
    )
    candidate = dataclasses.replace(
        candidate, execution=_eligible_execution(candidate)
    )
    opponents = {}
    for index, opponent in enumerate(config.opponents):
        if opponent.category in C._CHECKPOINT_PARITY_CATEGORIES:
            opponent_weights = tmp_path / f"opponent-{index}.weights.bin"
            opponent_weights.write_bytes(
                f"authenticated-opponent-{index}".encode("ascii")
            )
            opponents[opponent.opponent_id] = C.AgentInput(
                opponent.opponent_id,
                candidate.run_sh,
                {},
                opponent_weights,
                8,
                execution=candidate.execution,
                bind_submission=True,
            )
        else:
            opponents[opponent.opponent_id] = C.AgentInput(
                opponent.opponent_id,
                _run_sh(tmp_path, f"opponent-{index}"),
                {},
            )
    return candidate, opponents


def _fake_play(calls):
    def play(board, candidate, opponent, *, max_turn, config):
        calls.append(
            (
                board.board_key,
                candidate.agent_id,
                opponent.agent_id,
                max_turn,
                config,
            )
        )
        results = []
        for seat in (0, 1):
            reply_ms = (10.0, 1.0, 20.0, 1.0) if seat == 0 else (
                1.0,
                10.0,
                1.0,
                20.0,
            )
            results.append(
                ProcessGameResult(
                    candidate_id=candidate.agent_id,
                    opponent_id=opponent.agent_id,
                    candidate_seat=seat,
                    winner=seat,
                    score=1,
                    turns=2,
                    terminal=True,
                    dimension=(board.height, board.width),
                    protocol_faults=(),
                    illegal_actions=(0, 0),
                    noncanonical_passes=(0, 0),
                    forfeited=(False, False),
                    forfeit_kinds=(None, None),
                    clean_eof=(True, True),
                    reply_ms=reply_ms,
                    action_digests=("a" * 64, "b" * 64),
                )
            )
        return tuple(results)

    return play


def _trace_sidecar(tmp_path, records):
    with AT.ActionTraceSidecarWriter(tmp_path / "traces.jsonl") as writer:
        for record in records:
            writer.write_record(record)
    return writer.descriptor


def test_full_runner_expands_every_board_opponent_and_both_seats(tmp_path):
    manifest = _manifest()
    config = _config()
    candidate, opponents = _agents(tmp_path, config)
    calls = []

    records, coverage = C.run_evaluation(
        manifest,
        config,
        candidate,
        opponents,
        arena_runtime_eligible=True,
        play_fn=_fake_play(calls),
        board_fn=lambda board: board,
    )

    assert len(calls) == len(manifest.cases) * len(config.opponents)
    assert len(records) == 2 * len(calls)
    assert tuple(record.candidate_seat for record in records[0:2]) == (0, 1)
    assert [record.record_key for record in records] == sorted(
        (record.record_key for record in records),
        key=lambda key: (key[1], key[2], key[3]),
    )
    assert all(record.protocol_faults == 0 for record in records)
    assert all(record.illegal_actions == 0 for record in records)
    assert all(record.clean_eof for record in records)
    assert all(record.first_reply_ms == 10.0 for record in records)
    assert all(record.steady_p99_ms == pytest.approx(20.0) for record in records)
    assert coverage["exact_both_seat_coverage"]
    assert coverage["substantial_coverage"]
    assert coverage["runtime_safe"]
    assert not coverage["opponent_implementation_bound"]
    assert not coverage["eligible"]


def test_reference_runner_launches_every_bundled_process_without_jax_parity(
    tmp_path,
):
    manifest = _manifest()
    config = _config()
    candidate, _ = _agents(tmp_path / "agents", config)
    references = _references(tmp_path / "references")
    calls = []

    records, coverage = C.run_reference_evaluation(
        manifest,
        config,
        candidate,
        references,
        play_fn=_fake_play(calls),
        board_fn=lambda board: board,
    )

    assert len(calls) == len(manifest.cases) * len(C.BUNDLED_REFERENCE_IDS)
    assert len(records) == 2 * len(calls)
    assert {record.opponent_id for record in records} == set(
        C.BUNDLED_REFERENCE_IDS
    )
    assert coverage["exact_both_seat_coverage"]
    assert coverage["protocol_legal_latency_no_forfeit"]
    assert coverage["jax_parity_required"] is False
    assert coverage["eligible"]

    def slow_reference(board, candidate_agent, reference, *, max_turn, config):
        results = list(
            _fake_play([])(
                board,
                candidate_agent,
                reference,
                max_turn=max_turn,
                config=config,
            )
        )
        # Candidate is seat 0, so the odd samples belong to the reference.
        results[0] = dataclasses.replace(
            results[0],
            reply_ms=(10.0, 10.0, 20.0, config.later_deadline_s * 1000.0 + 1.0),
        )
        return tuple(results)

    unsafe_records, unsafe = C.run_reference_evaluation(
        manifest,
        config,
        candidate,
        references,
        play_fn=slow_reference,
        board_fn=lambda board: board,
    )
    assert any(
        record.steady_p99_ms > config.maximum_cpp_steady_p99_ms
        for record in unsafe_records
    )
    assert not unsafe["runtime_safe"]
    assert not unsafe["eligible"]


def test_quick_is_exactly_one_case_one_opponent_and_never_eligible(tmp_path):
    manifest = _manifest()
    config = _config()
    candidate, opponents = _agents(tmp_path, config)
    calls = []

    records, coverage = C.run_evaluation(
        manifest,
        config,
        candidate,
        opponents,
        profile=E.PROFILE_QUICK,
        arena_runtime_eligible=True,
        play_fn=_fake_play(calls),
        board_fn=lambda board: board,
    )

    assert len(calls) == 1
    assert len(records) == 2
    assert {record.board for record in records} == {manifest.cases[0]}
    assert {record.opponent_id for record in records} == {
        config.opponents[0].opponent_id
    }
    assert coverage["exact_both_seat_coverage"]
    assert not coverage["full_profile"]
    assert not coverage["eligible"]


def test_full_runner_accepts_stable_configured_opponent_subset(tmp_path):
    manifest = _manifest()
    config = _config()
    candidate, opponents = _agents(tmp_path, config)
    selected_ids = ("protected", "latest")
    selected = {opponent_id: opponents[opponent_id] for opponent_id in selected_ids}

    records, coverage = C.run_evaluation(
        manifest,
        config,
        candidate,
        selected,
        arena_runtime_eligible=True,
        play_fn=_fake_play([]),
        board_fn=lambda board: board,
    )

    assert len(records) == len(manifest.cases) * len(selected_ids) * 2
    assert coverage["opponent_scope"] == list(selected_ids)
    assert coverage["opponent_scope_sha256"] == E.canonical_sha256(
        list(selected_ids)
    )
    assert coverage["eligible"]


@pytest.mark.parametrize(
    ("trained", "ensemble"),
    ((False, 8), (True, 4)),
)
def test_full_shipping_gate_requires_checkpoint_verified_eight_way_weights(
    tmp_path, trained, ensemble
):
    manifest = _manifest()
    config = _config()
    candidate, opponents = _agents(
        tmp_path, config, trained=trained, ensemble=ensemble
    )
    records, coverage = C.run_evaluation(
        manifest,
        config,
        candidate,
        opponents,
        arena_runtime_eligible=True,
        play_fn=_fake_play([]),
        board_fn=lambda board: board,
    )

    assert len(records) == len(manifest.cases) * len(config.opponents) * 2
    assert not candidate.shipping_eligible
    assert not coverage["shipping_candidate_eligible"]
    assert not coverage["eligible"]


def test_validate_export_classifies_checkpoint_and_unverified_sources(
    tmp_path, monkeypatch
):
    weights = tmp_path / "weights.bin"
    checkpoint = tmp_path / "champion.checkpoint"
    weights.write_bytes(b"weights")
    checkpoint.write_bytes(b"checkpoint")
    unverified = C.ActorSourceProvenance("unverified", "b" * 64)
    verified = C.ActorSourceProvenance(
        "checkpoint_verified",
        "b" * 64,
        source_path=os.fspath(checkpoint),
        source_sha256=C.file_sha256(checkpoint),
        update_step=2,
        environment_steps=32,
    )
    monkeypatch.setattr(C, "unverified_actor_source", lambda path: unverified)
    monkeypatch.setattr(
        C,
        "verified_checkpoint_actor_source",
        lambda weights_path, checkpoint_path: verified,
    )

    assert not C.validate_export(weights).trained_eligible
    assert C.validate_export(weights, checkpoint).trained_eligible
    fixture_run = _run_sh(tmp_path, "fixture")
    _populate_submission(fixture_run, weights)
    fixture = C.AgentInput(
        "fixture",
        fixture_run,
        {},
        weights,
        8,
        C.ActorSourceProvenance(
            "fixture_verified", C.file_sha256(weights), fixture_seed=7
        ),
    )
    assert not fixture.shipping_eligible


def test_failed_process_results_are_retained_as_unsafe_rows(tmp_path):
    manifest = _manifest()
    config = _config()
    candidate, opponents = _agents(tmp_path, config)

    def failed_play(*args, **kwargs):
        safe = _fake_play([])(*args, **kwargs)
        return (
            dataclasses.replace(safe[0], noncanonical_passes=(1, 0)),
            dataclasses.replace(safe[1], reply_ms=(1.0, float("nan"))),
        )

    records, coverage = C.run_evaluation(
        manifest,
        config,
        candidate,
        opponents,
        arena_runtime_eligible=True,
        play_fn=failed_play,
        board_fn=lambda board: board,
    )

    assert len(records) == len(manifest.cases) * len(config.opponents) * 2
    assert coverage["exact_both_seat_coverage"]
    assert not coverage["runtime_safe"]
    assert not coverage["eligible"]
    assert all(record.protocol_faults > 0 for record in records)
    assert all(
        record.protocol_faults == 1
        for record in records
        if record.candidate_seat == 0
    )
    assert all(
        record.first_reply_ms > config.maximum_cpp_first_reply_ms
        or record.steady_p99_ms > config.maximum_cpp_steady_p99_ms
        for record in records
        if record.candidate_seat == 1
    )


def test_catalog_resolves_files_env_weights_ensemble_and_rejects_bad_json(tmp_path):
    config = _config()
    references = _references(tmp_path / "references")
    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"weights")
    rows = []
    selected = (config.opponents[2], config.opponents[0])
    for index, opponent in enumerate(selected):
        run_sh = _run_sh(tmp_path, f"catalog-{index}")
        rows.append(
            {
                "opponent_id": opponent.opponent_id,
                "run_sh": os.fspath(run_sh.relative_to(tmp_path)),
                "env": {"FIXTURE": str(index)},
                "weights": "weights.bin" if index == 0 else None,
                "ensemble": 4 if index == 0 else None,
            }
        )
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        json.dumps(
            {
                "format": C.CATALOG_FORMAT,
                "version": C.CATALOG_VERSION,
                "opponents": rows,
                "references": [
                    {
                        "reference_id": reference_id,
                        "run_sh": os.fspath(
                            reference.run_sh.relative_to(tmp_path)
                        ),
                    }
                    for reference_id, reference in references.items()
                ],
            }
        ),
        encoding="utf-8",
    )

    catalog, loaded_references, protected = C.load_catalog(catalog_path, config)
    assert list(catalog) == [opponent.opponent_id for opponent in selected]
    assert tuple(loaded_references) == C.BUNDLED_REFERENCE_IDS
    first = catalog[selected[0].opponent_id]
    assert first.weights == weights.resolve()
    assert first.env[C.WEIGHTS_ENV] == os.fspath(weights.resolve())
    assert first.env[C.ENSEMBLE_ENV] == "4"
    assert first.provenance()["run_sh"]["sha256"] == C.file_sha256(first.run_sh)
    assert first.provenance()["weights"]["sha256"] == C.file_sha256(weights)
    assert len(protected) == len(selected) + 1 + sum(
        len(members) for members in C.BUNDLED_REFERENCE_MEMBERS.values()
    )

    wrong_order = json.loads(catalog_path.read_text(encoding="utf-8"))
    wrong_order["references"].reverse()
    catalog_path.write_text(json.dumps(wrong_order), encoding="utf-8")
    with pytest.raises(ValueError, match="canonical order"):
        C.load_catalog(catalog_path, config)

    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"format":1,"format":2}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        C.load_json(duplicate, "duplicate fixture")
    nonfinite = tmp_path / "nonfinite.json"
    nonfinite.write_text('{"value":NaN}', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid numeric constant"):
        C.load_json(nonfinite, "nonfinite fixture")


def test_versioned_envelope_recomputes_hashes_coverage_and_sorted_rows(tmp_path):
    manifest = _manifest()
    config = _config()
    candidate, opponents = _agents(tmp_path, config)
    references = _references(tmp_path / "references")
    selected_ids = ("latest", "protected")
    selected = {opponent_id: opponents[opponent_id] for opponent_id in selected_ids}
    records, _ = C.run_evaluation(
        manifest,
        config,
        candidate,
        selected,
        arena_runtime_eligible=True,
        play_fn=_fake_play([]),
        board_fn=lambda board: board,
    )
    reference_records, _ = C.run_reference_evaluation(
        manifest,
        config,
        candidate,
        references,
        play_fn=_fake_play([]),
        board_fn=lambda board: board,
    )
    runtime = C._runtime_config(HarnessConfig(), E.TURN_LIMIT)
    protected = (
        *candidate.protected_files,
        *(
            item
            for opponent in selected.values()
            for item in opponent.protected_files
        ),
        *(
            item
            for reference in references.values()
            for item in C._reference_content_manifest(
                reference.agent_id, reference.run_sh
            )["protected_files"]
        ),
    )
    input_files = {
        "0000:manifest": {"path": "/fixture/manifest.json", "sha256": "1" * 64},
        "0001:config": {"path": "/fixture/config.json", "sha256": "2" * 64},
        "0002:opponent catalog": {
            "path": "/fixture/catalog.json",
            "sha256": "3" * 64,
        },
    }
    input_files.update(
        {
            f"{index:04d}:{role}": {
                "path": os.fspath(path),
                "sha256": C.file_sha256(path),
            }
            for index, (role, path) in enumerate(protected, start=3)
        }
    )
    provenance = {
        "arena_runtime": _arena_runtime(),
        "board_generation_contract": C.BOARD_GENERATION_CONTRACT,
        "candidate": candidate.provenance(),
        "environment_contract": C._environment_contract(),
        "input_files": input_files,
        "opponents": [
            selected[opponent_id].provenance()
            for opponent_id in selected_ids
        ],
        "opponent_scope": list(selected_ids),
        "opponent_scope_sha256": E.canonical_sha256(list(selected_ids)),
        "references": [
            C._reference_provenance(reference)
            for reference in references.values()
        ],
        "reference_scope": list(C.BUNDLED_REFERENCE_IDS),
        "reference_scope_sha256": E.canonical_sha256(
            list(C.BUNDLED_REFERENCE_IDS)
        ),
        "profile": E.PROFILE_FULL,
        "runner_version": C.RUNNER_VERSION,
        "runtime_config": runtime,
    }
    envelope = C.build_envelope(
        manifest,
        config,
        reversed(records),
        provenance,
        profile=E.PROFILE_FULL,
        reference_records=reversed(reference_records),
        action_trace_sidecar=_trace_sidecar(
            tmp_path, (*records, *reference_records)
        ),
    )

    assert envelope["format"] == C.ENVELOPE_FORMAT
    assert envelope["version"] == C.ENVELOPE_VERSION
    assert envelope["eligible"]
    assert envelope["manifest_sha256"] == manifest.sha256
    assert envelope["records_sha256"] == E.canonical_sha256(envelope["records"])
    assert envelope["reference_record_count"] == len(reference_records)
    assert envelope["reference_coverage"]["eligible"]
    assert envelope["reference_coverage"]["jax_parity_required"] is False
    assert envelope["provenance"]["runtime_config"] == runtime
    content = envelope["provenance"]["candidate"]["submission_content"]
    assert len(content["members"]) == len(C.PRODUCTION_ALLOWLIST) == 10
    assert content["content_manifest_sha256"] == E.canonical_sha256(
        content["members"]
    )
    Path(envelope["action_trace_sidecar"]["path"]).unlink()
    assert C.validate_envelope(envelope) == envelope

    output = tmp_path / "evidence" / "cpp.json"
    digest = C.atomic_write_json(output, envelope)
    assert output.read_bytes() == E.canonical_json_bytes(envelope)
    assert digest == hashlib_sha256(output.read_bytes())

    tampered = copy.deepcopy(envelope)
    tampered["coverage"]["actual_rows"] -= 1
    with pytest.raises(ValueError, match="does not match raw evidence"):
        C.validate_envelope(tampered)
    tampered = copy.deepcopy(envelope)
    tampered["records"][0]["score"] = -1
    with pytest.raises(ValueError, match="records SHA-256 mismatch"):
        C.validate_envelope(tampered)
    tampered = copy.deepcopy(envelope)
    del tampered["provenance"]["opponent_scope"]
    tampered["provenance_sha256"] = E.canonical_sha256(tampered["provenance"])
    with pytest.raises(ValueError, match="opponent_scope"):
        C.validate_envelope(tampered)
    tampered = copy.deepcopy(envelope)
    tampered["provenance"]["unexpected"] = True
    tampered["provenance_sha256"] = E.canonical_sha256(tampered["provenance"])
    with pytest.raises(ValueError, match="provenance fields mismatch"):
        C.validate_envelope(tampered)
    tampered = copy.deepcopy(envelope)
    tampered["provenance"]["input_files"] = {
        key: evidence
        for key, evidence in tampered["provenance"]["input_files"].items()
        if Path(evidence["path"]).name != "main.cpp"
    }
    tampered["provenance_sha256"] = E.canonical_sha256(tampered["provenance"])
    with pytest.raises(ValueError, match="do not bind candidate submission member"):
        C.validate_envelope(tampered)


def test_shipping_candidate_freezes_and_scrubs_runtime_environment(tmp_path):
    config = _config()
    candidate, _ = _agents(tmp_path, config)
    assert all(
        candidate.env[name] == value
        for name, value in C.PRODUCTION_RUNTIME_ENV.items()
    )
    assert set(candidate.process_agent.unset_env) == C.RUNTIME_CONTROL_ENV
    with pytest.raises(ValueError, match="conflicts with production default"):
        C.AgentInput(
            candidate.agent_id,
            candidate.run_sh,
            {"GENBOT_RUNTIME_DEADLINE_MS": "999"},
            candidate.weights,
            candidate.ensemble,
            candidate.actor_source,
        )
    with pytest.raises(ValueError, match="cannot disable runtime SIMD"):
        C.AgentInput(
            candidate.agent_id,
            candidate.run_sh,
            {"GENBOT_DISABLE_SIMD": "1"},
            candidate.weights,
            candidate.ensemble,
            candidate.actor_source,
        )


def hashlib_sha256(payload: bytes) -> str:
    import hashlib

    return hashlib.sha256(payload).hexdigest()


@pytest.mark.parametrize(
    ("version", "eligible"),
    (("g++ (fixture) 12.2.0", True), ("g++ (fixture) 13.2.0", False)),
)
def test_clean_build_ignores_stale_agent_and_binds_compiler_binary(
    tmp_path, monkeypatch, version, eligible
):
    config = _config()
    candidate, _ = _agents(tmp_path, config)
    stale_agent = candidate.run_sh.parent / "agent"
    stale_agent.write_bytes(b"stale ignored binary")
    stale_agent.chmod(0o755)
    compiler = tmp_path / "fixture-g++"
    compiler.write_bytes(b"fixture compiler executable")
    compiler.chmod(0o755)
    monkeypatch.setattr(C.shutil, "which", lambda requested: os.fspath(compiler))
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        if command[-1] == "--version":
            return subprocess.CompletedProcess(command, 0, version + "\n", "")
        staged_agent = Path(kwargs["cwd"]) / "agent"
        staged_agent.write_bytes(b"fresh clean-built binary")
        staged_agent.chmod(0o755)
        return subprocess.CompletedProcess(command, 0, "build output", "")

    with C.clean_built_candidate(
        candidate, compiler="fixture-g++", run_fn=fake_run
    ) as staged:
        staged_root = staged.run_sh.parent
        assert staged_root != candidate.run_sh.parent
        assert (staged_root / "agent").read_bytes() == b"fresh clean-built binary"
        assert set(path.name for path in staged_root.iterdir()) == {
            *C.PRODUCTION_ALLOWLIST,
            "agent",
        }
        assert staged.execution["compiler"]["sha256"] == C.file_sha256(compiler)
        assert staged.execution["agent"]["sha256"] == C.file_sha256(
            staged_root / "agent"
        )
        assert staged.execution["content_manifest_sha256"] == (
            candidate.submission_content["content_manifest_sha256"]
        )
        assert staged.shipping_eligible is eligible
        assert calls[1][1]["env"]["CXX"] == os.fspath(compiler.resolve())
    assert stale_agent.read_bytes() == b"stale ignored binary"
    assert not staged_root.exists()


def test_agent_input_rejects_actor_digest_not_bound_to_weights(tmp_path):
    run_sh = _run_sh(tmp_path, "digest-mismatch")
    weights = run_sh.parent / "weights.bin"
    weights.write_bytes(b"weights")
    _populate_submission(run_sh, weights)

    with pytest.raises(ValueError, match="digest does not match"):
        C.AgentInput(
            "candidate",
            run_sh,
            {},
            weights,
            8,
            C.ActorSourceProvenance("unverified", "f" * 64),
        )


def test_output_alias_symlink_and_incomplete_full_scope_fail_closed(tmp_path):
    source = tmp_path / "manifest.json"
    source.write_text("{}", encoding="utf-8")
    hardlink = tmp_path / "hardlink.json"
    os.link(source, hardlink)
    with pytest.raises(ValueError, match="aliases manifest"):
        C.validate_output_path(hardlink, (("manifest", source),))
    symlink = tmp_path / "symlink.json"
    symlink.symlink_to(source)
    with pytest.raises(ValueError, match="symlink"):
        C.atomic_write_json(symlink, {"safe": True})

    manifest = _manifest()
    config = _config(
        minimum_cpp_board_pairs=len(manifest.cases) * len(_opponents()) + 1
    )
    candidate, opponents = _agents(tmp_path / "agents", config)
    with pytest.raises(ValueError, match="cannot meet configured"):
        C.run_evaluation(
            manifest,
            config,
            candidate,
            opponents,
            play_fn=_fake_play([]),
            board_fn=lambda board: board,
        )
