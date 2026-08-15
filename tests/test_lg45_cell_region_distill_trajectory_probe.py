import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import lg45_cell_region_distill_trajectory_probe as CLI
from training.lg45 import cell_region_distill as D
from training.lg45 import cell_region_distill_fork as F
from training.lg45 import cell_region_distill_probe as P
from training.lg45 import cell_region_distill_trajectory_probe as T


def _sha(character="a"):
    return character * 64


def _pair():
    value = {
        "format": "generals-bots.lg45-cell-region-distill-fork-matched-pair",
        "version": 1,
        "pair_id": "trajectory-test",
        "parent_snapshot": {"snapshot_sha256": _sha("1")},
        "base_distillation": {"contract_sha256": _sha("2")},
        "arms": {"type1": 1.0, "type2": 2.0},
        "remedy": {},
        "input_cache": {"payload_sha256": _sha("3")},
        "teacher_cache": {"payload_sha256": _sha("4")},
        "training_window": {
            "start": 512,
            "end_exclusive": 1024,
            "max_fork_updates": 64,
            "gradient_accumulation_steps": 8,
            "same_rows_and_order_for_both_arms": True,
        },
        "source": {"source_sha256": _sha("5")},
        "state_inheritance": [],
        "optimizer_reset_allowed": False,
        "sample_replay_allowed": False,
    }
    value["pair_sha256"] = T.identity_sha256(value)
    return value


def _run_contract(pair):
    return {
        "contract_sha256": _sha("6"),
        "fork": {
            "arm": "type1",
            "early_pass_type_multiplier": 1.0,
            "pair": pair,
        },
    }


def _summary(step):
    examples = step * 8
    return {
        "step": step,
        "examples_seen": examples,
        "sampler_epoch": 0,
        "sampler_cursor": examples,
        "optimizer_step": step,
        "fresh_parameter_count": D.FRESH_PARAMETER_COUNT,
        "gradient_accumulation_steps": 8,
        "parent_step": 64,
        "parent_examples_seen": 512,
        "parent_sampler_cursor": 512,
        "fork_updates": step - 64,
        "fork_examples_seen": examples - 512,
        "training_row_start": 512,
        "training_row_end_exclusive": examples,
    }


def _contract(count=512):
    pair = _pair()
    run = _run_contract(pair)
    return T.build_contract(
        pair=pair,
        prior_contract=run,
        future_contract=run,
        prior_checkpoint_sha256=_sha("7"),
        future_checkpoint_sha256=_sha("8"),
        prior_summary=_summary(96),
        future_summary=_summary(128),
        prior_generation=2,
        future_generation=4,
        prior_slot=0,
        future_slot=0,
        prior_health_sha256=_sha("9"),
        future_health_sha256=_sha("a"),
        health_prefix_sha256=_sha("b"),
        health_extension_sha256=_sha("c"),
        selector=P.fixed_row_selector(
            start=3584,
            count=count,
            plan_samples=4096,
            trained_prefix=1024,
        ),
        source={"source_sha256": _sha("d")},
        runtime={
            "algorithm": "single-process-prior-then-future-sequential-physical-b1"
        },
    )


def _losses(count=8):
    matrix = np.zeros((count, 2, len(T.LOSS_FIELDS)), np.float32)
    index = {name: T.LOSS_FIELDS.index(name) for name in T.LOSS_FIELDS}
    matrix[:, 0, index["total"]] = 1.0
    matrix[:, 1, index["total"]] = 0.8
    matrix[:, 0, index["move_kl"]] = 0.7
    matrix[:, 1, index["move_kl"]] = 0.6
    matrix[:, 0, index["type_kl"]] = 0.10
    matrix[:, 1, index["type_kl"]] = 0.101
    matrix[:, 0, index["build_kl"]] = 0.02
    matrix[:, 1, index["build_kl"]] = 0.0205
    matrix[:, :, index["value_kl"]] = 0.01
    return matrix


def test_contract_binds_exact_same_arm_clocks_and_rules():
    value = _contract()
    assert T.validate_contract(value) == value
    assert value["checkpoints"]["prior"]["clock"]["step"] == 96
    assert value["checkpoints"]["future"]["clock"]["step"] == 128
    assert value["continuation"]["training_rows"] == [768, 1024]
    assert value["acceptance_rules"] == T.ACCEPTANCE_RULES
    assert value["full_development_rules"] == T.FULL_DEVELOPMENT_RULES


@pytest.mark.parametrize(
    "mutate",
    (
        lambda pair, prior, future, ps, fs: future["fork"].update(arm="type2"),
        lambda pair, prior, future, ps, fs: fs.update(step=127),
        lambda pair, prior, future, ps, fs: fs.update(examples_seen=1016),
        lambda pair, prior, future, ps, fs: pair["training_window"].update(
            end_exclusive=1032
        ),
    ),
)
def test_contract_rejects_arm_clock_or_window_drift(mutate):
    pair = _pair()
    prior = _run_contract(pair)
    future = copy.deepcopy(prior)
    prior_summary = _summary(96)
    future_summary = _summary(128)
    mutate(pair, prior, future, prior_summary, future_summary)
    if prior["fork"]["pair"] is not pair:
        prior["fork"]["pair"] = pair
    if future["fork"]["pair"].get("training_window") != pair["training_window"]:
        future["fork"]["pair"] = pair
    pair["pair_sha256"] = T.identity_sha256(
        {key: value for key, value in pair.items() if key != "pair_sha256"}
    )
    prior["fork"]["pair"] = pair
    future["fork"]["pair"] = pair
    with pytest.raises(T.TrajectoryProbeError):
        T.build_contract(
            pair=pair,
            prior_contract=prior,
            future_contract=future,
            prior_checkpoint_sha256=_sha("7"),
            future_checkpoint_sha256=_sha("8"),
            prior_summary=prior_summary,
            future_summary=future_summary,
            prior_generation=2,
            future_generation=4,
            prior_slot=0,
            future_slot=0,
            prior_health_sha256=_sha("9"),
            future_health_sha256=_sha("a"),
            health_prefix_sha256=_sha("b"),
            health_extension_sha256=_sha("c"),
            selector=P.fixed_row_selector(
                start=3584,
                count=512,
                plan_samples=4096,
                trained_prefix=1024,
            ),
            source={"source_sha256": _sha("d")},
            runtime={
                "algorithm": "single-process-prior-then-future-sequential-physical-b1"
            },
        )


def test_report_applies_preregistered_acceptance_and_readiness_exactly():
    count = 512
    losses = _losses(count)
    start = 3584
    type_column = T.LOSS_FIELDS.index("type_kl")
    for row in F.PREREGISTERED_EARLY_PASS_ROWS:
        losses[row - start, 0, type_column] = 3.0
        losses[row - start, 1, type_column] = 2.9
    report = T.bind_report(
        contract=_contract(count),
        losses=losses,
        phases=np.zeros(count, np.int32),
        is_build=np.zeros(count, bool),
        record_indices=np.arange(count),
        ticks=np.arange(count),
        early_pass_eligible=np.isin(
            np.arange(start, start + count), F.PREREGISTERED_EARLY_PASS_ROWS
        ),
        elapsed_seconds=1.0,
    )
    assert T.validate_report(report) == report
    gates = report["metrics"]["gates"]
    assert gates["accepted"] is True
    assert gates["opening_type_nonworsened_count"] == 5
    assert gates["full_development_ready"] is False


def test_report_fails_acceptance_when_only_three_opening_rows_do_not_worsen():
    count = 512
    losses = _losses(count)
    start = 3584
    type_column = T.LOSS_FIELDS.index("type_kl")
    registered = list(F.PREREGISTERED_EARLY_PASS_ROWS)
    for index, row in enumerate(registered):
        losses[row - start, 0, type_column] = 3.0
        losses[row - start, 1, type_column] = 2.9 if index < 3 else 3.1
    report = T.bind_report(
        contract=_contract(count),
        losses=losses,
        phases=np.zeros(count, np.int32),
        is_build=np.zeros(count, bool),
        record_indices=np.arange(count),
        ticks=np.arange(count),
        early_pass_eligible=np.zeros(count, bool),
        elapsed_seconds=0.0,
    )
    assert report["metrics"]["gates"]["opening_type_nonworsened_count"] == 3
    assert report["metrics"]["gates"]["accepted"] is False


def test_report_rejects_gate_tamper():
    count = 512
    report = T.bind_report(
        contract=_contract(count),
        losses=_losses(count),
        phases=np.zeros(count, np.int32),
        is_build=np.zeros(count, bool),
        record_indices=np.arange(count),
        ticks=np.arange(count),
        early_pass_eligible=np.zeros(count, bool),
        elapsed_seconds=0.0,
    )
    tampered = copy.deepcopy(report)
    tampered["metrics"]["gates"]["accepted"] = not report["metrics"]["gates"][
        "accepted"
    ]
    tampered["report_sha256"] = T.identity_sha256(
        {key: value for key, value in tampered.items() if key != "report_sha256"}
    )
    with pytest.raises(T.TrajectoryProbeError, match="metrics"):
        T.validate_report(tampered)


def test_reused_paired_scan_forwards_physical_b1_in_prior_then_future_order():
    from training.lg45 import cell_region_distill_paired_probe as PP

    calls = []

    def forward(copied, fresh, one_input):
        del copied
        calls.append(one_input.planes.shape)
        value = jnp.asarray(fresh, jnp.float32) * one_input.planes[0, 0, 0]
        return D.V2_NETWORK.LG45Outputs(
            move_logits=jnp.zeros((8, 1, 1), jnp.float32),
            build_logits=jnp.zeros((1, 1), jnp.float32),
            type_logits=jnp.stack((value, -value, jnp.float32(0.0))),
            value_logits=jnp.zeros((128,), jnp.float32),
            value=jnp.float32(0.0),
        )

    config = D.DistillConfig(plan_samples=4096)
    evaluate = PP.make_paired_sequential_probe(forward, config)
    # NamedTuple-style scan inputs are covered by the frozen paired-probe tests;
    # here eval_shape proves that no leading N dimension reaches one forward.
    from training.lg45 import network as N

    actor = N.ActorInputs(
        planes=jnp.ones((3, 57, 1, 1), jnp.float32),
        history=jnp.ones((3, 2, 2400), jnp.float32),
        move_mask8=jnp.ones((3, 8, 1, 1), jnp.bool_),
        build_mask=jnp.zeros((3, 1, 1), jnp.bool_),
        active=jnp.zeros((3, 1, 1), jnp.bool_),
    )
    teachers = D.TeacherBatch(
        move_logits=jnp.zeros((3, 8, 1, 1), jnp.float32),
        build_logits=jnp.zeros((3, 1, 1), jnp.float32),
        type_logits=jnp.zeros((3, 3), jnp.float32),
        value_logits=jnp.zeros((3, 128), jnp.float32),
    )
    shaped = jax.eval_shape(evaluate, None, 1.0, 2.0, actor, teachers)
    assert shaped.shape == (3, 2, len(T.LOSS_FIELDS))
    assert calls and set(calls) == {(57, 1, 1)}
def _health_clock(step):
    return {
        "step": step,
        "optimizer_step": step,
        "examples_seen": step * 8,
        "sampler_epoch": 0,
        "sampler_cursor": step * 8,
        "parent_step": 64,
        "parent_examples_seen": 512,
        "parent_sampler_cursor": 512,
        "fork_updates": step - 64,
        "fork_examples_seen": step * 8 - 512,
        "training_row_start": 512,
        "training_row_end_exclusive": step * 8,
        "gradient_accumulation_steps": 8,
        "fresh_parameter_count": D.FRESH_PARAMETER_COUNT,
    }


def _health_event(event, step, contract, **extra):
    return {
        "format": CLI.FORK_RUNNER.HEALTH_FORMAT,
        "version": CLI.FORK_RUNNER.HEALTH_VERSION,
        "event": event,
        "contract_sha256": contract,
        **_health_clock(step),
        **extra,
    }


def _write_health(path, records):
    path.write_bytes(
        b"".join(CLI._canonical_json(row) + b"\n" for row in records)
    )


def test_health_continuation_requires_byte_identical_prefix_and_exact_updates(
    tmp_path,
):
    contract = _sha("1")
    prior_checkpoint = _sha("2")
    future_checkpoint = _sha("3")
    prior = [
        _health_event(
            "complete",
            96,
            contract,
            checkpoint_sha256=prior_checkpoint,
            save_generation=2,
        )
    ]
    extension = [
        _health_event(
            "resume",
            96,
            contract,
            checkpoint_sha256=prior_checkpoint,
            save_generation=2,
        )
    ]
    for step in range(97, 129):
        checkpoint = None
        if step == 112:
            checkpoint = _sha("4")
        elif step == 128:
            checkpoint = future_checkpoint
        extension.append(
            _health_event(
                "update",
                step,
                contract,
                checkpoint_sha256=checkpoint,
                dynamic_early_pass_type_multiplier=1.0,
                gradient_norm=2.0,
                clipped_gradient_norm=1.0,
                learning_rate=1.0e-4,
                update_seconds=0.01,
                loss={name: 0.1 for name in F.ForkLoss._fields},
            )
        )
    extension.append(
        _health_event(
            "complete",
            128,
            contract,
            checkpoint_sha256=future_checkpoint,
            save_generation=4,
        )
    )
    prior_path = tmp_path / "prior.jsonl"
    future_path = tmp_path / "future.jsonl"
    _write_health(prior_path, prior)
    _write_health(future_path, prior + extension)
    identity = CLI._validate_health_continuation(
        prior_path=prior_path,
        future_path=future_path,
        contract_sha256=contract,
        prior_checkpoint_sha256=prior_checkpoint,
        expected_prior_health_sha256=CLI.BASE._file_sha256(prior_path),
        future_checkpoint_sha256=future_checkpoint,
        M=F,
    )
    assert identity["health_prefix_sha256"] == CLI.hashlib.sha256(
        prior_path.read_bytes()
    ).hexdigest()
    assert set(identity) == {
        "prior_health_sha256",
        "future_health_sha256",
        "health_prefix_sha256",
        "health_extension_sha256",
    }

    bad = copy.deepcopy(prior + extension)
    bad[10]["examples_seen"] += 8
    _write_health(future_path, bad)
    with pytest.raises(F.DistillForkError, match="examples_seen"):
        CLI._validate_health_continuation(
            prior_path=prior_path,
            future_path=future_path,
            contract_sha256=contract,
            prior_checkpoint_sha256=prior_checkpoint,
            expected_prior_health_sha256=CLI.BASE._file_sha256(prior_path),
            future_checkpoint_sha256=future_checkpoint,
            M=F,
        )


def test_trajectory_cli_source_binds_new_and_frozen_probe_sources():
    source = CLI.source_identity()
    assert source["source_sha256"] == CLI._identity_sha256(
        {name: value for name, value in source.items() if name != "source_sha256"}
    )
    assert set(source["files"]) == set(CLI.SOURCE_FILES)
    assert source["paired_probe_source"] == CLI.PAIRED_RUNNER.source_identity()
