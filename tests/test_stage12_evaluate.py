"""Focused tests for the Stage 12 production evaluation orchestrator."""

from __future__ import annotations

import copy
import dataclasses
import inspect
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jrandom
import numpy as np
import pytest

from competition import arena_attestation as AA
from competition import action_trace as AT
from competition import fixed_boards as FB
from scripts import stage10_evaluate as STAGE10
from scripts import stage12_cpp_evaluate as CPP
from scripts import stage12_evaluate as S
from training import deployed_policy as DP
from training import final_evaluation as E
from training import network as N
from training import population_collector as PC


def _manifest() -> E.HeldOutManifest:
    return E.HeldOutManifest("stage12-runner", (E.BoardCase(900, 18, 18),))


def _config() -> E.EvaluationConfig:
    bundled = tuple(
        E.OpponentSpec(name, E.CATEGORY_BUNDLED)
        for name in PC.SCRIPT_NAMES
    )
    return E.EvaluationConfig(
        candidate_id="candidate",
        opponents=(
            *bundled,
            E.OpponentSpec("latest", E.CATEGORY_LATEST),
            E.OpponentSpec("protected", E.CATEGORY_PROTECTED),
            E.OpponentSpec("exploiter", E.CATEGORY_EXPLOITER),
            E.OpponentSpec("hard", E.CATEGORY_HARD),
            E.OpponentSpec(E.ABLATION_NO_BUILD, E.CATEGORY_ABLATION),
            E.OpponentSpec(E.ABLATION_NO_TACTICAL, E.CATEGORY_ABLATION),
            E.OpponentSpec(E.ABLATION_NO_ENSEMBLE, E.CATEGORY_ABLATION),
        ),
        minimum_baseline_ids=(
            *PC.SCRIPT_NAMES,
            "latest",
        ),
        minimum_independent_boards=1,
        minimum_cpp_board_pairs=1,
        bootstrap_resamples=1,
    )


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
def _evidence() -> E.SeedEvidence:
    return E.SeedEvidence.from_mapping(
        {
            "training": (1,),
            "curriculum": (2,),
            "hard_mining": (3,),
            "model_selection": (4,),
        }
    )


def _catalog(config: E.EvaluationConfig, checkpoint_paths) -> dict:
    checkpoints = iter(checkpoint_paths)
    opponents = {}
    for opponent in config.opponents:
        if opponent.category == E.CATEGORY_ABLATION:
            continue
        if opponent.category == E.CATEGORY_BUNDLED:
            opponents[opponent.opponent_id] = {
                "kind": S.POLICY_SCRIPT,
                "script": opponent.opponent_id,
            }
        else:
            opponents[opponent.opponent_id] = {
                "kind": "checkpoint",
                "path": str(next(checkpoints)),
            }
    return {
        "format": S.CATALOG_FORMAT,
        "version": S.CATALOG_VERSION,
        "opponents": opponents,
    }


def _policies(config: E.EvaluationConfig):
    params = jnp.asarray(0, dtype=jnp.int32)
    candidate = S.JaxPolicy.network(config.candidate_id, params)
    policies = {}
    for opponent in config.opponents:
        if opponent.category == E.CATEGORY_ABLATION:
            policies[opponent.opponent_id] = S.JaxPolicy.network(
                opponent.opponent_id,
                params,
                DP.resolve_variant(opponent.opponent_id),
            )
        elif opponent.category == E.CATEGORY_BUNDLED:
            policies[opponent.opponent_id] = S.JaxPolicy.script(
                opponent.opponent_id,
                opponent.opponent_id,
            )
        else:
            policies[opponent.opponent_id] = S.JaxPolicy.network(
                opponent.opponent_id, params
            )
    return candidate, policies


def _fake_play(initial, candidate, opponent, *, boards, **_kwargs):
    del opponent
    assert len(initial) == len(boards)
    assert candidate.variant == DP.FULL
    return tuple(
        tuple(
            S.JaxOutcome(1, 3, seat, True, ("a" * 64,) * 3)
            for _ in boards
        )
        for seat in (0, 1)
    )


def _cpp_records(manifest, config):
    return tuple(
        E.CppGameRecord(
            config.candidate_id,
            opponent.opponent_id,
            board,
            seat,
            1,
            3,
            action_digests=("a" * 64,) * 3,
        )
        for board in manifest.cases
        for opponent in config.opponents
        if opponent.opponent_id == "latest"
        for seat in (0, 1)
    )


def _cpp_reference_records(manifest, config):
    return tuple(
        E.CppGameRecord(
            config.candidate_id,
            reference_id,
            board,
            seat,
            1,
            3,
            action_digests=("b" * 64,) * 3,
        )
        for board in manifest.cases
        for reference_id in CPP.BUNDLED_REFERENCE_IDS
        for seat in (0, 1)
    )


def _trace_sidecar(tmp_path, records):
    with AT.ActionTraceSidecarWriter(tmp_path / "traces.jsonl") as writer:
        for record in records:
            writer.write_record(record)
    return writer.descriptor


def _policy_provenance(
    config, checkpoint_sha="c" * 64, actor_sha="a" * 64
):
    opponents = []
    checkpoint_index = 10
    actor_index = 100
    for opponent in config.opponents:
        if opponent.category == E.CATEGORY_ABLATION:
            opponents.append(
                {
                    "opponent_id": opponent.opponent_id,
                    "kind": "candidate_ablation",
                    "variant": DP.resolve_variant(opponent.opponent_id).name,
                }
            )
        elif opponent.category == E.CATEGORY_BUNDLED:
            opponents.append(
                {
                    "opponent_id": opponent.opponent_id,
                    "kind": S.POLICY_SCRIPT,
                    "script": opponent.opponent_id,
                }
            )
        else:
            opponents.append(
                {
                    "opponent_id": opponent.opponent_id,
                    "kind": "checkpoint",
                    "path": f"/{opponent.opponent_id}.ckpt",
                    "sha256": f"{checkpoint_index:064x}",
                    "actor_export_sha256": f"{actor_index:064x}",
                }
            )
            checkpoint_index += 1
            actor_index += 1
    return {
        "candidate_checkpoint": {
            "path": "/candidate.ckpt",
            "sha256": checkpoint_sha,
        },
        "candidate_actor_export_sha256": actor_sha,
        "candidate_training_seed": 1,
        "opponents": opponents,
        "seed_evidence": _evidence().to_dict(),
    }


def _outer_inputs(cpp_reference=None):
    inputs = {
        "manifest": {"path": "/manifest.json", "sha256": "1" * 64},
        "config": {"path": "/config.json", "sha256": "2" * 64},
        "seed evidence": {"path": "/seeds.json", "sha256": "3" * 64},
        "opponent catalog": {
            "path": "/catalog.json",
            "sha256": "4" * 64,
        },
    }
    if cpp_reference is not None:
        inputs["C++ records"] = {
            "path": cpp_reference["path"],
            "sha256": cpp_reference["sha256"],
        }
    return inputs

def _cpp_provenance(
    config,
    actor_sha="a" * 64,
    checkpoint_sha="c" * 64,
    opponent_actor_sha=f"{100:064x}",
):
    members = [
        {
            "path": f"{CPP.SUBMISSION_ROOT}/{name}",
            "nbytes": 1,
            "sha256": (
                "2" * 64
                if name == "weights.bin"
                else "1" * 64
                if name == "run.sh"
                else f"{index + 1:064x}"
            ),
            "mode": "0755" if name in CPP.SCRIPT_MEMBERS else "0644",
        }
        for index, name in enumerate(CPP.PRODUCTION_ALLOWLIST)
    ]
    content_sha = E.canonical_sha256(members)
    opponent_members = [
        {
            **member,
            "sha256": "d" * 64
            if member["path"].endswith("/weights.bin")
            else member["sha256"],
        }
        for member in members
    ]
    opponent_content_sha = E.canonical_sha256(opponent_members)
    scope = ["latest"]
    references = []
    reference_inputs = {}
    for reference_index, (reference_id, relative_paths) in enumerate(
        CPP.BUNDLED_REFERENCE_MEMBERS.items()
    ):
        reference_members = []
        for member_index, relative_path in enumerate(relative_paths):
            member_sha = f"{1000 + reference_index * 100 + member_index:064x}"
            member = {
                "path": f"/references/{reference_id}/{relative_path}",
                "relative_path": relative_path,
                "sha256": member_sha,
                "nbytes": 1,
                "mode": (
                    "0755"
                    if relative_path in CPP._REFERENCE_EXECUTABLE_MEMBERS
                    else "0644"
                ),
            }
            reference_members.append(member)
            reference_inputs[
                f"{100 + reference_index * 10 + member_index:04d}:"
                f"bundled reference '{reference_id}' {relative_path}"
            ] = {"path": member["path"], "sha256": member_sha}
        references.append(
            {
                "reference_id": reference_id,
                "run_sh": {
                    "path": reference_members[0]["path"],
                    "sha256": reference_members[0]["sha256"],
                },
                "env": {},
                "content_manifest_sha256": E.canonical_sha256(reference_members),
                "members": reference_members,
            }
        )
    execution = {
        "method": CPP.CLEAN_BUILD_METHOD,
        "passed": True,
        "content_manifest_sha256": content_sha,
        "arena_compiler_eligible": True,
        "compiler": {
            "requested": "g++",
            "path": "/usr/bin/g++",
            "sha256": "3" * 64,
            "version": "g++ 12.2.0",
            "arena_compatible": True,
        },
        "agent": {
            "sha256": "4" * 64,
            "nbytes": 1,
            "mode": "0755",
        },
        "build": {
            "command": ["./build.sh"],
            "returncode": 0,
            "stdout_sha256": "5" * 64,
            "stderr_sha256": "6" * 64,
        },
    }
    return {
        "arena_runtime": _arena_runtime(),
        "board_generation_contract": CPP.BOARD_GENERATION_CONTRACT,
        "runner_version": CPP.RUNNER_VERSION,
        "candidate": {
            "agent_id": config.candidate_id,
            "run_sh": {"path": "/run.sh", "sha256": "1" * 64},
            "env": {
                **CPP.PRODUCTION_RUNTIME_ENV,
                CPP.WEIGHTS_ENV: "/candidate/weights.bin",
                CPP.ENSEMBLE_ENV: "8",
            },
            "weights": {
                "path": "/candidate/weights.bin",
                "sha256": "2" * 64,
                "actor_export_sha256": actor_sha,
            },
            "ensemble": 8,
            "actor_source": {
                "actor_export_sha256": actor_sha,
                "fixture_seed": None,
                "kind": "checkpoint_verified",
                "source_path": "/candidate.ckpt",
                "source_sha256": checkpoint_sha,
                "trained_eligible": True,
                "update_step": 1,
                "environment_steps": 1024,
            },
            "shipping_eligible": True,
            "submission_content": {
                "content_manifest_sha256": content_sha,
                "members": members,
            },
            "execution": execution,
        },
        "environment_contract": CPP._environment_contract(),
        "input_files": {
            "0000:manifest": {"path": "/manifest.json", "sha256": "7" * 64},
            "0001:config": {"path": "/config.json", "sha256": "8" * 64},
            "0002:opponent catalog": {
                "path": "/catalog.json",
                "sha256": "9" * 64,
            },
            "0003:candidate checkpoint": {
                "path": "/candidate.ckpt",
                "sha256": checkpoint_sha,
            },
            **{
                f"{index + 4:04d}:candidate submission {name}": {
                    "path": f"/candidate/{name}",
                    "sha256": member["sha256"],
                }
                for index, (name, member) in enumerate(
                    zip(CPP.PRODUCTION_ALLOWLIST, members, strict=True)
                )
            },
            "0020:opponent 'latest' weights": {
                "path": "/latest/weights.bin",
                "sha256": "d" * 64,
            },
            **reference_inputs,
        },
        "opponents": [
            {
                "agent_id": "latest",
                "run_sh": {"path": "/run.sh", "sha256": "1" * 64},
                "env": {
                    **CPP.PRODUCTION_RUNTIME_ENV,
                    CPP.WEIGHTS_ENV: "/latest/weights.bin",
                    CPP.ENSEMBLE_ENV: "8",
                },
                "weights": {
                    "path": "/latest/weights.bin",
                    "sha256": "d" * 64,
                    "actor_export_sha256": opponent_actor_sha,
                },
                "ensemble": 8,
                "actor_source": None,
                "shipping_eligible": False,
                "submission_content": {
                    "content_manifest_sha256": opponent_content_sha,
                    "members": opponent_members,
                },
                "execution": execution,
            }
        ],
        "opponent_scope": scope,
        "opponent_scope_sha256": E.canonical_sha256(scope),
        "references": references,
        "reference_scope": list(CPP.BUNDLED_REFERENCE_IDS),
        "reference_scope_sha256": E.canonical_sha256(
            list(CPP.BUNDLED_REFERENCE_IDS)
        ),
        "profile": E.PROFILE_FULL,
        "runtime_config": CPP._runtime_config(
            CPP.HarnessConfig(), E.TURN_LIMIT
        ),
    }


def _full_report(manifest, config, cpp_records=()):
    candidate, policies = _policies(config)
    return S.run_evaluation(
        manifest,
        config,
        _evidence(),
        candidate,
        policies,
        cpp_records=cpp_records,
        play_fn=_fake_play,
    )


def test_trace_sidecars_are_loaded_only_after_an_aggregate_mismatch():
    manifest = _manifest()
    config = _config()
    cpp_records = _cpp_records(manifest, config)
    matching = _full_report(manifest, config, cpp_records)

    def unexpected_scanner(_keys, _sink):
        raise AssertionError("matching roots must not open action-trace sidecars")

    assert S.localize_action_trace_mismatches(
        matching, unexpected_scanner, unexpected_scanner
    ) == ()

    changed = list(cpp_records)
    changed[0] = E.CppGameRecord(
        changed[0].candidate_id,
        changed[0].opponent_id,
        changed[0].board,
        changed[0].candidate_seat,
        changed[0].score,
        changed[0].turns,
        action_digests=("f" * 64, "a" * 64, "a" * 64),
    )
    mismatching = _full_report(manifest, config, changed)
    key = changed[0].case_key
    calls = []

    def jax_scanner(keys, sink):
        calls.append(("jax", keys))
        sink(
            AT.ActionTraceEntry(
                config.candidate_id, E.RUNNER_JAX, *key, ("a" * 64,) * 3
            )
        )
        return 1

    def cpp_scanner(keys, sink):
        calls.append(("cpp", keys))
        sink(AT.action_trace_entry_from_record(changed[0]))
        return 1

    diagnostics = S.localize_action_trace_mismatches(
        mismatching, jax_scanner, cpp_scanner
    )
    assert [item[0] for item in calls] == ["jax", "cpp"]
    assert diagnostics[0]["first_divergent_turn"] == 0
    assert diagnostics[0]["jax_action_sha256"] == "a" * 64
    assert diagnostics[0]["cpp_action_sha256"] == "f" * 64


def test_trace_mismatch_localization_scans_once_and_checks_candidate_identity():
    keys = tuple((f"{index:010d}:18x18", "latest", index % 2) for index in range(9))
    jax_entries = {
        key: AT.ActionTraceEntry(
            "candidate", E.RUNNER_JAX, key[0], key[1], key[2], ("a" * 64,)
        )
        for key in keys
    }
    cpp_entries = {
        key: AT.ActionTraceEntry(
            "candidate", E.RUNNER_CPP, key[0], key[1], key[2], ("b" * 64,)
        )
        for key in keys
    }
    evaluation = {
        "coverage": {
            "cpp": {
                "jax_action_parity_mismatches": [
                    {
                        "board_key": key[0],
                        "opponent_id": key[1],
                        "candidate_seat": key[2],
                        "reason": "action_trace_mismatch",
                    }
                    for key in keys
                ]
            }
        },
        "records": [
            {
                "candidate_id": "candidate",
                "runner": runner,
                "board_key": key[0],
                "opponent_id": key[1],
                "candidate_seat": key[2],
                "turns": 1,
                "action_trace_sha256": entries[key].action_trace_sha256,
            }
            for runner, entries in (
                (E.RUNNER_JAX, jax_entries),
                (E.RUNNER_CPP, cpp_entries),
            )
            for key in keys
        ],
    }
    scan_sizes = []

    def scan(entries):
        def scanner(selected_keys, sink):
            scan_sizes.append(len(selected_keys))
            for key in selected_keys:
                sink(entries[key])
            return len(selected_keys)

        return scanner

    diagnostics = S.localize_action_trace_mismatches(
        evaluation, scan(jax_entries), scan(cpp_entries)
    )
    assert len(diagnostics) == len(keys)
    assert scan_sizes == [len(keys), len(keys)]

    wrong_candidate = dict(jax_entries)
    wrong_candidate[keys[0]] = dataclasses.replace(
        wrong_candidate[keys[0]], candidate_id="other-candidate"
    )
    with pytest.raises(ValueError, match="does not match compact row"):
        S.localize_action_trace_mismatches(
            evaluation, scan(wrong_candidate), scan(cpp_entries)
        )


def test_board_generation_matches_stage10_and_real_jit_last_turn():
    board = E.BoardCase(7, 18, 18)
    actual = S.generate_fixed_board(board)
    cpp = CPP.generate_fixed_board(board)
    shared = FB.generate_evaluation_board(board)
    expected = STAGE10.generate_fixed_board(7, (18, 18))
    assert S.generate_fixed_board is CPP.generate_fixed_board
    assert S.generate_fixed_board is FB.generate_evaluation_board
    assert STAGE10.generate_fixed_board is FB.generate_fixed_board
    assert {
        S.BOARD_GENERATION_CONTRACT,
        CPP.BOARD_GENERATION_CONTRACT,
        FB.BOARD_GENERATION_CONTRACT,
    } == {"stage10_seed_dimension_fold_in_pool16_v1"}
    for comparison in (cpp, shared, expected):
        for left, right in zip(
            jax.tree.leaves(actual),
            jax.tree.leaves(comparison),
            strict=True,
        ):
            np.testing.assert_array_equal(left, right)

    state = actual._replace(time=jnp.int32(E.TURN_LIMIT - 1))
    candidate = S.JaxPolicy.network(
        "candidate", N.init_actor(jrandom.PRNGKey(0))
    )
    opponent = S.JaxPolicy.script("pass-opponent", "pass")
    outcomes = S.play_games_batched(
        (state,), candidate, opponent, boards=(board,)
    )
    for (outcome,) in outcomes:
        assert (outcome.score, outcome.turns, outcome.winner, outcome.terminal) == (
            0,
            1,
            -1,
            False,
        )
        assert len(outcome.action_digests) == 1
        assert len(outcome.action_digests[0]) == 64
        int(outcome.action_digests[0], 16)


def test_candidate_opponent_selection_stays_python_static_by_orientation():
    source = inspect.getsource(S._play_games_device)
    assert "for orientation in (0, 1)" in source
    assert "jax.lax.cond" not in source
    assert "jax.vmap(orientation)" not in source


def test_catalog_requires_bundled_scripts_and_checkpoint_networks(tmp_path):
    config = _config()
    checkpoints = []
    for index in range(4):
        path = tmp_path / f"opponent-{index}.ckpt"
        path.write_bytes(bytes((index,)))
        checkpoints.append(path)
    document = _catalog(config, checkpoints)
    path = tmp_path / "catalog.json"
    path.write_bytes(E.canonical_json_bytes(document))
    normalized, resolved = S.load_catalog(path, config)
    assert set(resolved) == set(checkpoints)
    assert {
        spec["script"]
        for spec in normalized.values()
        if spec["kind"] == S.POLICY_SCRIPT
    } == set(PC.SCRIPT_NAMES)

    broken = copy.deepcopy(document)
    broken["opponents"]["latest"] = {"kind": "script", "script": "pass"}
    path.write_bytes(E.canonical_json_bytes(broken))
    with pytest.raises(ValueError, match="only CATEGORY_BUNDLED"):
        S.load_catalog(path, config)

    broken = copy.deepcopy(document)
    broken["opponents"]["hunter"]["script"] = "pass"
    path.write_bytes(E.canonical_json_bytes(broken))
    with pytest.raises(ValueError, match="every bundled script exactly once"):
        S.load_catalog(path, config)


def test_full_cpp_binding_raw_full_rejection_and_tamper(tmp_path):
    manifest = _manifest()
    config = _config()
    cpp_records = _cpp_records(manifest, config)
    reference_records = _cpp_reference_records(manifest, config)
    trace_sidecar = _trace_sidecar(
        tmp_path, (*cpp_records, *reference_records)
    )
    cpp_envelope = CPP.build_envelope(
        manifest,
        config,
        cpp_records,
        _cpp_provenance(config),
        profile=E.PROFILE_FULL,
        reference_records=reference_records,
        action_trace_sidecar=trace_sidecar,
    )
    assert cpp_envelope["eligible"]
    cpp_path = tmp_path / "cpp.json"
    cpp_path.write_bytes(E.canonical_json_bytes(cpp_envelope))
    loaded = S.load_cpp_evidence(
        cpp_path, manifest, config, E.PROFILE_FULL
    )
    report = _full_report(manifest, config, loaded.records)
    cpp_reference = loaded.provenance_reference()
    provenance = S.build_provenance(
        report,
        inputs=_outer_inputs(cpp_reference),
        policy_inputs=_policy_provenance(config),
        cpp_evidence=cpp_reference,
    )
    envelope = S.build_envelope(report, provenance)
    S.validate_envelope(envelope)
    assert envelope["provenance"]["cpp_evidence"][
        "submission_content_manifest_sha256"
    ]

    tampered = copy.deepcopy(envelope)
    tampered["provenance"]["cpp_evidence"][
        "candidate_actor_export_sha256"
    ] = "f" * 64
    tampered["provenance_sha256"] = E.canonical_sha256(tampered["provenance"])
    with pytest.raises(ValueError, match="actor digest reference mismatch"):
        S.validate_envelope(tampered)

    mismatched = copy.deepcopy(cpp_envelope)
    mismatched["provenance"]["candidate"]["actor_source"][
        "actor_export_sha256"
    ] = "d" * 64
    with pytest.raises(ValueError, match="actor-export digest relationship"):
        CPP.build_envelope(
            manifest,
            config,
            cpp_records,
            mismatched["provenance"],
            profile=E.PROFILE_FULL,
            reference_records=reference_records,
            action_trace_sidecar=trace_sidecar,
        )

    mismatched_opponent = CPP.build_envelope(
        manifest,
        config,
        cpp_records,
        _cpp_provenance(config, opponent_actor_sha="f" * 64),
        profile=E.PROFILE_FULL,
        reference_records=reference_records,
        action_trace_sidecar=trace_sidecar,
    )
    mismatched_path = tmp_path / "cpp-opponent-mismatch.json"
    mismatched_path.write_bytes(E.canonical_json_bytes(mismatched_opponent))
    mismatched_evidence = S.load_cpp_evidence(
        mismatched_path, manifest, config, E.PROFILE_FULL
    )
    mismatched_reference = mismatched_evidence.provenance_reference()
    with pytest.raises(ValueError, match="opponent actor identity mismatch"):
        S.build_provenance(
            _full_report(manifest, config, mismatched_evidence.records),
            inputs=_outer_inputs(mismatched_reference),
            policy_inputs=_policy_provenance(config),
            cpp_evidence=mismatched_reference,
        )

    raw_path = tmp_path / "raw.json"
    raw_path.write_bytes(
        E.canonical_json_bytes([row.to_dict() for row in cpp_records])
    )
    with pytest.raises(ValueError, match="quick-profile only"):
        S.load_cpp_evidence(raw_path, manifest, config, E.PROFILE_FULL)
    assert (
        S.load_cpp_evidence(raw_path, manifest, config, E.PROFILE_QUICK).kind
        == "raw_quick_rows"
    )
    raw_path.write_bytes(raw_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="canonical JSON"):
        S.load_cpp_evidence(raw_path, manifest, config, E.PROFILE_QUICK)


def test_outer_provenance_is_exact_and_turn_limit_is_immutable():
    manifest = _manifest()
    config = _config()
    candidate, policies = _policies(config)
    with pytest.raises(ValueError, match="turn limit must equal 1200"):
        S.run_evaluation(
            manifest,
            config,
            _evidence(),
            candidate,
            policies,
            max_turn=E.TURN_LIMIT - 1,
            play_fn=_fake_play,
        )

    report = _full_report(manifest, config)
    provenance = S.build_provenance(
        report,
        inputs=_outer_inputs(),
        policy_inputs=_policy_provenance(config),
        cpp_evidence=None,
    )
    envelope = S.build_envelope(report, provenance)
    S.validate_envelope(envelope)

    mutations = (
        (("extra",), True, "provenance fields mismatch"),
        (("board_generation_contract",), "wrong", "board-generation contract"),
        (("runner_version",), S.RUNNER_VERSION + 1, "runner version"),
        (("turn_limit",), E.TURN_LIMIT - 1, "turn limit"),
        (("jax_version",), "wrong", "JAX version"),
        (("shipping_variant", "ensemble"), 1, "shipping variant"),
        (("versions", "wire_abi_version"), -1, "ABI/version"),
        (("inputs", "manifest", "extra"), True, "input 'manifest' fields"),
        (("policy_inputs", "opponents"), [], "opponent count"),
        (
            ("policy_inputs", "candidate_training_seed"),
            999,
            "absent from training seed evidence",
        ),
    )
    for path, replacement, match in mutations:
        tampered = copy.deepcopy(envelope)
        target = tampered["provenance"]
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = replacement
        tampered["provenance_sha256"] = E.canonical_sha256(
            tampered["provenance"]
        )
        with pytest.raises(ValueError, match=match):
            S.validate_envelope(tampered)


def test_quick_cli_writes_canonical_ineligible_envelope(tmp_path, monkeypatch):
    manifest = _manifest()
    config = _config()
    candidate_path = tmp_path / "candidate.ckpt"
    candidate_path.write_bytes(b"candidate")
    checkpoints = []
    for index in range(4):
        path = tmp_path / f"network-{index}.ckpt"
        path.write_bytes(f"network-{index}".encode())
        checkpoints.append(path)
    inputs = {
        "manifest": (tmp_path / "manifest.json", manifest.to_dict()),
        "config": (tmp_path / "config.json", config.to_dict()),
        "seed": (tmp_path / "seed.json", _evidence().to_dict()),
        "catalog": (
            tmp_path / "catalog.json",
            _catalog(config, checkpoints),
        ),
    }
    for path, value in inputs.values():
        path.write_bytes(E.canonical_json_bytes(value))

    def fake_load(candidate_checkpoint, parsed_config, catalog):
        del catalog
        candidate, policies = _policies(parsed_config)
        opponent_provenance = []
        checkpoint_actor_index = 200
        for opponent in parsed_config.opponents:
            if opponent.category == E.CATEGORY_ABLATION:
                opponent_provenance.append(
                    {
                        "opponent_id": opponent.opponent_id,
                        "kind": "candidate_ablation",
                        "variant": DP.resolve_variant(opponent.opponent_id).name,
                    }
                )
            elif opponent.category == E.CATEGORY_BUNDLED:
                opponent_provenance.append(
                    {
                        "opponent_id": opponent.opponent_id,
                        "kind": S.POLICY_SCRIPT,
                        "script": opponent.opponent_id,
                    }
                )
            else:
                spec = inputs["catalog"][1]["opponents"][opponent.opponent_id]
                opponent_provenance.append(
                    {
                        "opponent_id": opponent.opponent_id,
                        "kind": "checkpoint",
                        "path": spec["path"],
                        "sha256": S.file_sha256(spec["path"]),
                        "actor_export_sha256": f"{checkpoint_actor_index:064x}",
                    }
                )
                checkpoint_actor_index += 1
        provenance = {
            "candidate_checkpoint": {
                "path": str(candidate_checkpoint.resolve()),
                "sha256": S.file_sha256(candidate_checkpoint),
            },
            "candidate_actor_export_sha256": "a" * 64,
            "candidate_training_seed": 1,
            "opponents": opponent_provenance,
        }
        return candidate, policies, provenance

    real_run_evaluation = S.run_evaluation

    def fake_run(manifest, config, evidence, candidate, policies, **kwargs):
        return real_run_evaluation(
            manifest,
            config,
            evidence,
            candidate,
            policies,
            profile=kwargs["profile"],
            cpp_records=kwargs["cpp_records"],
            play_fn=_fake_play,
            trace_sink=kwargs["trace_sink"],
        )

    monkeypatch.setattr(S, "load_policies", fake_load)
    monkeypatch.setattr(S, "run_evaluation", fake_run)
    output = tmp_path / "result.json"
    arguments = [
        "--candidate-checkpoint",
        str(candidate_path),
        "--manifest",
        str(inputs["manifest"][0]),
        "--config",
        str(inputs["config"][0]),
        "--seed-evidence",
        str(inputs["seed"][0]),
        "--opponent-catalog",
        str(inputs["catalog"][0]),
        "--output",
        str(output),
        "--quick",
    ]
    assert S.main(arguments) == 0
    result = json.loads(output.read_text())
    S.validate_envelope(result)
    Path(result["provenance"]["action_trace_sidecar"]["path"]).unlink()
    S.validate_envelope(result)
    assert result["evaluation"]["profile"] == E.PROFILE_QUICK
    assert not result["evaluation"]["gates"]["passed"]
    assert output.read_bytes() == E.canonical_json_bytes(result)

    gated = tmp_path / "gated.json"
    gated_args = arguments.copy()
    gated_args[gated_args.index(str(output))] = str(gated)
    gated_args.append("--require-jax-gate")
    assert S.main(gated_args) == 1

    cpp_path = tmp_path / "cpp-evidence.json"
    cpp_path.write_bytes(b"cpp")
    cpp_sidecar = tmp_path / "cpp-action-traces.jsonl"
    cpp_sidecar.write_bytes(b"authenticated-source-sidecar")
    fake_cpp = S.LoadedCppEvidence(
        (),
        str(cpp_path.resolve()),
        S.file_sha256(cpp_path),
        envelope={
            "action_trace_sidecar": {"path": str(cpp_sidecar.resolve())}
        },
    )
    monkeypatch.setattr(
        S,
        "load_cpp_evidence",
        lambda *_args, **_kwargs: fake_cpp,
    )
    collision_args = arguments.copy()
    collision_args[collision_args.index(str(output))] = str(
        tmp_path / "collision-result.json"
    )
    collision_args.extend(
        (
            "--cpp-records",
            str(cpp_path),
            "--action-traces-output",
            str(cpp_sidecar),
        )
    )
    with pytest.raises(ValueError, match=r"aliases C\+\+ action-trace sidecar"):
        S.main(collision_args)
    assert cpp_sidecar.read_bytes() == b"authenticated-source-sidecar"
