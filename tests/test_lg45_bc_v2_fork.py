from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import jax.numpy as jnp
import pytest

from scripts import lg45_train_bc_v2_fork as T
from training.lg45 import bc as BC
from training.lg45 import bc_v2 as V2
from training.lg45 import bc_v2_fork as F
from training.lg45 import checkpoint as K
from training.lg45.spec import DEFAULT_SPEC
from training.run4 import learner as L


def _concurrent_claim_worker(target, worker, ready, start, results):
    ready.put(worker)
    start.wait()
    try:
        claim = F.claim_fresh_cache_build(target, {"worker": worker})
    except Exception as error:
        results.put(("error", worker, type(error).__name__, str(error)))
    else:
        results.put(("claimed", worker, claim["claim_sha256"]))


def _parent_config() -> BC.BCConfig:
    return BC.BCConfig(batch_size=2, plan_samples=8, seed=17)


def _parent_identity() -> F.ParentIdentity:
    return F.ParentIdentity(
        checkpoint_sha256="a" * 64,
        run_contract_sha256="b" * 64,
        config_sha256="c" * 64,
        source_sha256="d" * 64,
        data_sha256="e" * 64,
        step=10,
        examples_seen=20,
        sampler_epoch=2,
        sampler_cursor=4,
        optimizer_step=10,
        batch_size=2,
        plan_samples=8,
    )


def _parent_state() -> BC.BCTrainState:
    params = {"w": jnp.asarray((1.0, 2.0), jnp.float32)}
    moments = {"w": jnp.asarray((0.1, 0.2), jnp.float32)}
    optimizer = L.AdamState(
        count=jnp.asarray(10, jnp.int32),
        first_moment=moments,
        second_moment={"w": moments["w"] + 1.0},
    )
    return BC.BCTrainState(
        params=params,
        optimizer=optimizer,
        step=jnp.asarray(10, jnp.int32),
        examples_seen=jnp.asarray(20, jnp.uint32),
        sampler_epoch=jnp.asarray(2, jnp.int32),
        sampler_cursor=jnp.asarray(4, jnp.int32),
        rng_key=jnp.asarray((11, 12), jnp.uint32),
    )


def test_matched_arms_have_one_declared_difference_and_one_pair_identity():
    parent_config = _parent_config()
    control = F.matched_config(
        parent_config, arm="control", batch_size=1, plan_samples=6
    )
    treatment = F.matched_config(
        parent_config, arm="treatment", batch_size=1, plan_samples=6
    )
    control_dict = control.to_dict()
    treatment_dict = treatment.to_dict()
    differing = {
        key for key in control_dict if control_dict[key] != treatment_dict[key]
    }
    assert differing == {"paired_d4_coefficient"}
    assert control.paired_d4_coefficient == 0.0
    assert treatment.paired_d4_coefficient == 0.1
    control_pair = F.bind_pair_identity(
        pair_id="unit-pair",
        parent=_parent_identity(),
        config=control,
        data_sha256="f" * 64,
        source_sha256="1" * 64,
        materialization={"mode": "direct"},
    )
    treatment_pair = F.bind_pair_identity(
        pair_id="unit-pair",
        parent=_parent_identity(),
        config=treatment,
        data_sha256="f" * 64,
        source_sha256="1" * 64,
        materialization={"mode": "direct"},
    )
    assert control_pair == treatment_pair


def test_synthetic_fork_rebases_only_sampler_and_uses_lineage_offset():
    state = _parent_state()
    parent_config = _parent_config()
    config = F.matched_config(
        parent_config, arm="control", batch_size=1, plan_samples=6
    )
    rebased = F.rebase_parent_state(state, parent_config, config)
    for name in ("params", "optimizer", "step", "examples_seen", "rng_key"):
        assert getattr(rebased, name) is getattr(state, name)
    assert int(rebased.sampler_epoch) == 3
    assert int(rebased.sampler_cursor) == 2
    F.validate_lineage_counters(
        step=10,
        examples_seen=20,
        sampler_epoch=3,
        sampler_cursor=2,
        optimizer_step=10,
        config=config,
        parent=_parent_identity(),
    )
    # Two fork b1 updates: global step is 12 but global examples are 22,
    # deliberately not the invalid step*new_batch value 12.
    F.validate_lineage_counters(
        step=12,
        examples_seen=22,
        sampler_epoch=3,
        sampler_cursor=4,
        optimizer_step=12,
        config=config,
        parent=_parent_identity(),
    )
    with pytest.raises(F.ForkContractError, match="lineage offset"):
        F.validate_lineage_counters(
            step=12,
            examples_seen=12,
            sampler_epoch=2,
            sampler_cursor=0,
            optimizer_step=12,
            config=config,
            parent=_parent_identity(),
        )


class TinyState(NamedTuple):
    value: object
    step: object


def _checkpoint_contract():
    return K.bind_run_contract(
        {
            "format": K.RUN_CONTRACT_FORMAT,
            "version": K.RUN_CONTRACT_VERSION,
            "purpose": "bc-v2-fork-test",
        }
    )


def test_save_generation_alternates_slots_even_when_all_steps_are_even(tmp_path):
    contract = _checkpoint_contract()
    checkpoints = tmp_path / "checkpoints"
    saved = []
    for generation, step in enumerate((10, 12, 14)):
        saved.append(
            F.save_generation_checkpoint(
                checkpoints,
                TinyState(jnp.asarray(step, jnp.int32), jnp.asarray(step, jnp.int32)),
                contract,
                step=step,
                generation=generation,
                metadata={"sampler_epoch": 0, "sampler_cursor": 0},
            )
        )
    assert [item.slot for item in saved] == [0, 1, 0]
    state, loaded_contract, metadata, latest = F.load_generation_checkpoint(
        checkpoints,
        expected_contract_sha256=contract["contract_sha256"],
        registry={"TinyState": TinyState},
    )
    assert loaded_contract == contract
    assert latest.generation == 2 and latest.step == 14 and latest.slot == 0
    assert metadata["save_generation"] == 2
    assert int(state.value) == 14

    pointer_path = checkpoints / "latest.json"
    pointer = json.loads(pointer_path.read_bytes())
    pointer["save_generation"] = 3
    body = dict(pointer)
    body.pop("payload_sha256")
    pointer["payload_sha256"] = F.identity_sha256(body)
    pointer_path.write_text(json.dumps(pointer), encoding="utf-8")
    with pytest.raises(F.ForkContractError, match="pointer contract"):
        F.load_generation_checkpoint(
            checkpoints,
            expected_contract_sha256=contract["contract_sha256"],
            registry={"TinyState": TinyState},
        )


def _base_loss(offset: float) -> BC.BCLoss:
    scalar = lambda value: jnp.asarray(value + offset, jnp.float32)
    return BC.BCLoss(
        total=scalar(1.0),
        type=scalar(2.0),
        move=scalar(3.0),
        build=scalar(4.0),
        value=scalar(5.0),
        type_accuracy=scalar(0.1),
        move_accuracy=scalar(0.2),
        build_accuracy=scalar(0.3),
        move_count=jnp.asarray(1, jnp.int32),
        build_count=jnp.asarray(2, jnp.int32),
        pass_count=jnp.asarray(3, jnp.int32),
        illegal_count=jnp.asarray(0, jnp.int32),
    )


def test_health_flattening_logs_every_nested_v2_loss_component():
    consistency = V2.ConsistencyLoss(
        total=jnp.asarray(0.5, jnp.float32),
        type=jnp.asarray(0.1, jnp.float32),
        move=jnp.asarray(0.2, jnp.float32),
        build=jnp.asarray(0.3, jnp.float32),
        value=jnp.asarray(0.4, jnp.float32),
        move_count=jnp.asarray(1, jnp.int32),
        build_count=jnp.asarray(1, jnp.int32),
    )
    diagnostics = V2.TrainDiagnostics(
        loss=V2.BCV2Loss(
            total=jnp.asarray(2.0, jnp.float32),
            supervised=jnp.asarray(1.5, jnp.float32),
            build_decision=jnp.asarray(0.6, jnp.float32),
            build_decision_count=jnp.asarray(1, jnp.int32),
            consistency=consistency,
            base=_base_loss(0.0),
            paired=_base_loss(0.5),
        ),
        gradient_norm=jnp.asarray(7.0, jnp.float32),
        clipped_gradient_norm=jnp.asarray(1.0, jnp.float32),
        learning_rate=jnp.asarray(1.0e-4, jnp.float32),
    )
    config = F.matched_config(
        _parent_config(), arm="treatment", batch_size=1
    )
    metrics = F.diagnostics_metrics(diagnostics, config)
    required = {
        "loss_total",
        "loss_supervised",
        "loss_build_decision",
        "build_decision_count",
        "loss_consistency_total",
        "loss_consistency_type",
        "loss_consistency_move",
        "loss_consistency_build",
        "loss_consistency_value",
        "consistency_move_count",
        "consistency_build_count",
        "weighted_build_decision",
        "weighted_consistency",
        "gradient_norm",
        "clipped_gradient_norm",
        "learning_rate",
    }
    for prefix in ("base", "paired"):
        required.update(
            {
                f"{prefix}_loss_total",
                f"{prefix}_loss_type",
                f"{prefix}_loss_move",
                f"{prefix}_loss_build",
                f"{prefix}_loss_value",
                f"{prefix}_type_accuracy",
                f"{prefix}_move_accuracy",
                f"{prefix}_build_accuracy",
                f"{prefix}_move_count",
                f"{prefix}_build_count",
                f"{prefix}_pass_count",
                f"{prefix}_illegal_count",
            }
        )
    assert set(metrics) == required
    assert metrics["weighted_consistency"] == pytest.approx(0.05)


def test_run_contracts_bind_same_pair_and_different_arms():
    parent = _parent_identity()
    source = {
        "format": "source",
        "version": 1,
        "source_sha256": "1" * 64,
    }
    dataset = SimpleNamespace(attestation={"format": "data", "version": 1})
    runtime = {"backend": "cpu"}
    requirements = {"device_count": 1}
    contracts = {}
    for arm in ("control", "treatment"):
        config = F.matched_config(_parent_config(), arm=arm, batch_size=1)
        contracts[arm] = T.build_run_contract(
            arm=arm,
            pair_id="unit-pair",
            config=config,
            parent=parent,
            dataset=dataset,
            source=source,
            platform="cpu",
            runtime_identity=runtime,
            runtime_requirements=requirements,
            parent_run_dir=Path("/authenticated/parent-run"),
            materialization={"mode": "shared", "payload_sha256": "2" * 64},
            spec=DEFAULT_SPEC,
            F=F,
            K=K,
        )
    assert (
        contracts["control"]["fork"]["pair"]
        == contracts["treatment"]["fork"]["pair"]
    )
    assert contracts["control"]["config"]["paired_d4_coefficient"] == 0.0
    assert contracts["treatment"]["config"]["paired_d4_coefficient"] == 0.1


def test_source_identity_and_parent_output_guard(tmp_path):
    identity = T.source_identity()
    assert "training/lg45/bc_v2_fork.py" in identity["files"]
    assert "scripts/lg45_train_bc_v2_fork.py" in identity["files"]
    parent_run = tmp_path / "parent-run"
    milestones = parent_run / "checkpoints" / "milestones"
    milestones.mkdir(parents=True)
    parent = milestones / "parent.checkpoint"
    parent.write_bytes(b"checkpoint")
    with pytest.raises(ValueError, match="disjoint"):
        T._guard_parent_disjoint(parent, parent_run, parent_run / "fork")
    wrong_parent = tmp_path / "wrong-parent"
    wrong_parent.mkdir()
    with pytest.raises(ValueError, match="outside the declared parent run"):
        T._guard_parent_disjoint(
            parent, wrong_parent, tmp_path / "sibling-fork"
        )
    T._guard_parent_disjoint(parent, parent_run, tmp_path / "sibling-fork")


def test_shared_cache_and_output_must_be_disjoint(tmp_path):
    cache = tmp_path / "shared-cache"
    cache.mkdir()
    T._guard_shared_cache_disjoint(cache, tmp_path / "arm")
    with pytest.raises(ValueError, match="shared cache"):
        T._guard_shared_cache_disjoint(cache, cache / "arm")


def test_shared_manifest_revalidation_is_digest_bound(tmp_path):
    cache = tmp_path / "shared-cache"
    cache.mkdir()
    manifest = cache / "manifest.json"
    manifest.write_bytes(b"sealed\n")
    identity = {
        "mode": "shared-read-only",
        "path": str(cache.resolve()),
        "manifest_sha256": K.file_sha256(manifest),
    }
    identity.update(
        {
            "contract_sha256": "1" * 64,
            "payload_sha256": "2" * 64,
            "epoch": 0,
            "plan_sha256": "3" * 64,
            "samples": 1,
            "shard_size": 1,
            "materializer_source_sha256": "4" * 64,
            "writes_allowed": False,
        }
    )
    F.revalidate_shared_materialization_manifest(identity)
    manifest.write_bytes(b"changed\n")
    with pytest.raises(ValueError, match="manifest changed"):
        F.revalidate_shared_materialization_manifest(identity)


def test_cache_build_claim_is_exclusive_and_stale_fail_closed(tmp_path):
    target = tmp_path / "cache"
    claim = F.claim_fresh_cache_build(target, {"pid": 1, "purpose": "test"})
    lock = Path(claim["lock_path"])
    assert lock.is_dir()
    assert json.loads((lock / "owner.json").read_bytes()) == claim
    with pytest.raises(F.ForkContractError, match="exclusive or stale claim"):
        F.claim_fresh_cache_build(target, {"pid": 2, "purpose": "racer"})
    assert not target.exists()


def test_concurrent_spawn_allows_exactly_one_cache_claim(tmp_path):
    import multiprocessing

    context = multiprocessing.get_context("spawn")
    ready = context.Queue()
    start = context.Event()
    results = context.Queue()
    target = tmp_path / "cache"
    workers = [
        context.Process(
            target=_concurrent_claim_worker,
            args=(str(target), worker, ready, start, results),
        )
        for worker in (1, 2)
    ]
    for process in workers:
        process.start()
    assert {ready.get(timeout=15), ready.get(timeout=15)} == {1, 2}
    start.set()
    observed = [results.get(timeout=15), results.get(timeout=15)]
    for process in workers:
        process.join(timeout=15)
        assert process.exitcode == 0
    assert [item[0] for item in observed].count("claimed") == 1
    assert [item[0] for item in observed].count("error") == 1
    error = next(item for item in observed if item[0] == "error")
    assert error[2] == "ForkContractError"
    assert "exclusive or stale claim" in error[3]
    assert not target.exists()


def test_cache_claim_rechecks_target_after_atomic_mkdir(tmp_path, monkeypatch):
    target = tmp_path / "cache"
    original_mkdir = F.os.mkdir

    def racing_mkdir(path, mode):
        original_mkdir(path, mode)
        original_mkdir(target, 0o700)

    monkeypatch.setattr(F.os, "mkdir", racing_mkdir)
    with pytest.raises(F.ForkContractError, match="appeared after"):
        F.claim_fresh_cache_build(target, {"pid": 1})
    lock = tmp_path / ".cache.build-lock-v1"
    assert lock.is_dir()
    assert not (lock / "owner.json").exists()


def test_cache_build_claim_completion_is_exclusive(tmp_path):
    target = tmp_path / "cache"
    claim = F.claim_fresh_cache_build(target, {"pid": 1})
    target.mkdir()
    manifest = target / "manifest.json"
    manifest.write_bytes(b"sealed\n")
    cache_identity = {
        "mode": "shared-read-only",
        "path": str(target.resolve()),
        "manifest_sha256": K.file_sha256(manifest),
        "contract_sha256": "a" * 64,
        "payload_sha256": "b" * 64,
        "epoch": 0,
        "plan_sha256": "c" * 64,
        "samples": 1,
        "shard_size": 1,
        "materializer_source_sha256": "d" * 64,
        "writes_allowed": False,
    }
    completion = F.complete_cache_build_claim(claim, cache_identity)
    assert completion["cache"] == cache_identity
    with pytest.raises(FileExistsError):
        F.complete_cache_build_claim(claim, cache_identity)
