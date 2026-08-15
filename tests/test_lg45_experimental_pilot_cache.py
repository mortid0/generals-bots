from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from scripts import lg45_prepare_experimental_pilot_cache as C
from training.lg45 import bc as BC
from training.lg45 import bc_v2_fork as F
from training.lg45 import checkpoint as K
from training.lg45 import experimental_pilot as P
from training.lg45 import replay as R


def _architecture(name: str, digit: str):
    return {
        "architecture": name,
        "semantic_sha256": digit * 64,
        "config_sha256": chr(ord(digit) + 1) * 64,
    }


class _Dataset:
    def __init__(self, *, mismatch: bool = False):
        self.calls = []
        self.mismatch = mismatch

    def make_epoch_plan(
        self,
        epoch,
        *,
        samples,
        seed,
        build_fraction,
        augment_d4,
    ):
        self.calls.append(
            (epoch, samples, seed, build_fraction, augment_d4)
        )
        indices = np.arange(samples, dtype=np.int64)
        if self.mismatch and len(self.calls) == 2:
            indices = indices.copy()
            indices[0] = samples + 1
        return R.EpochPlan(
            epoch=epoch,
            sample_indices=indices,
            symmetries=np.arange(samples, dtype=np.int32) % 8,
            phases=np.arange(samples, dtype=np.int32) % 5,
            is_build=np.arange(samples, dtype=np.int32) % 101 == 0,
            # A malicious/eccentric producer could repeat a digest, so the
            # proof must still compare every typed array byte-for-byte.
            sha256="a" * 64,
        )


def _parent_config():
    return BC.BCConfig(
        full_blocks=11,
        active_depth=3,
        batch_size=2,
        plan_samples=65536,
        seed=20260814,
    )


def _parent():
    return P.ImmutableV2Parent(
        checkpoint_sha256="1" * 64,
        run_contract_sha256="2" * 64,
        config_sha256="3" * 64,
        source_sha256="4" * 64,
        data_sha256=P.identity_sha256({"sealed": True}),
        checkpoint_step=32768,
    )


def test_independent_architecture_plans_are_proven_byte_identical_epoch0_4096():
    dataset = _Dataset()
    plan, proof = C.prove_identical_epoch0_plans(
        dataset,
        _parent_config(),
        _architecture("adaptive-role", "5"),
        _architecture("cell-region-k32", "7"),
        P=P,
    )
    assert len(dataset.calls) == 2
    assert all(call[:2] == (0, 4096) for call in dataset.calls)
    assert dataset.calls[0] == dataset.calls[1]
    assert plan.epoch == proof["epoch"] == 0
    assert len(plan) == proof["samples"] == 4096
    assert proof["byte_identical"] is True
    assert proof["epoch16_accepted"] is False
    assert proof["common_sampler_objective"][
        "build_decision_coefficient"
    ] == 0.0
    assert proof["common_sampler_objective"]["build_positive_weight"] == 1.0
    assert proof["common_sampler_objective"]["paired_supervision"] is True
    assert proof["common_sampler_objective"]["paired_d4_coefficient"] == 0.0
    assert set(proof["field_sha256"]) == set(C.PLAN_ARRAY_FIELDS)
    assert (
        proof["architectures"]["adaptive-role"]["plan_sha256"]
        == proof["architectures"]["cell-region-k32"]["plan_sha256"]
    )
    body = dict(proof)
    declared = body.pop("proof_sha256")
    assert C.identity_sha256(body) == declared


def test_plan_proof_checks_arrays_even_when_declared_plan_digest_matches():
    with pytest.raises(C.ExperimentalCacheError, match="sample_indices differs"):
        C.prove_identical_epoch0_plans(
            _Dataset(mismatch=True),
            _parent_config(),
            _architecture("adaptive-role", "5"),
            _architecture("cell-region-k32", "7"),
            P=P,
        )


def _proof():
    _, proof = C.prove_identical_epoch0_plans(
        _Dataset(),
        _parent_config(),
        _architecture("adaptive-role", "5"),
        _architecture("cell-region-k32", "7"),
        P=P,
    )
    return proof


def test_binding_covers_parent_data_base_source_builder_and_cache_contract():
    parent = _parent()
    proof = _proof()
    cache_contract = {
        "epoch": 0,
        "samples": 4096,
        "plan_sha256": proof["plan_sha256"],
        "source_sha256": parent.source_sha256,
        "contract_sha256": "8" * 64,
    }
    binding = C.build_cache_binding(
        parent=parent,
        data_attestation={"sealed": True},
        base_source={"source_sha256": parent.source_sha256},
        builder_source={"source_sha256": "9" * 64},
        plan_proof=proof,
        cache_contract=cache_contract,
        P=P,
    )
    assert binding["parent"] == parent.to_dict()
    assert binding["data_sha256"] == parent.data_sha256
    assert binding["base_materializer_source_sha256"] == parent.source_sha256
    assert binding["builder_source_sha256"] == "9" * 64
    body = dict(binding)
    declared = body.pop("binding_sha256")
    assert C.identity_sha256(body) == declared

    with pytest.raises(C.ExperimentalCacheError, match="data identities"):
        C.build_cache_binding(
            parent=parent,
            data_attestation={"sealed": False},
            base_source={"source_sha256": parent.source_sha256},
            builder_source={"source_sha256": "9" * 64},
            plan_proof=proof,
            cache_contract=cache_contract,
            P=P,
        )
    wrong_parent = dataclasses.replace(parent, source_sha256="0" * 64)
    with pytest.raises(C.ExperimentalCacheError, match="materializer source"):
        C.build_cache_binding(
            parent=wrong_parent,
            data_attestation={"sealed": True},
            base_source={"source_sha256": parent.source_sha256},
            builder_source={"source_sha256": "9" * 64},
            plan_proof=proof,
            cache_contract=cache_contract,
            P=P,
        )


def _cache_identity(root: Path, proof, parent):
    manifest = root / "manifest.json"
    manifest.write_bytes(b"sealed manifest\n")
    return {
        "mode": "shared-read-only",
        "path": str(root.resolve()),
        "manifest_sha256": K.file_sha256(manifest),
        "contract_sha256": "a" * 64,
        "payload_sha256": "b" * 64,
        "epoch": 0,
        "plan_sha256": proof["plan_sha256"],
        "samples": 4096,
        "shard_size": 256,
        "materializer_source_sha256": parent.source_sha256,
        "writes_allowed": False,
    }


def test_public_cache_wrapper_accepts_only_epoch0_and_rejects_epoch16(tmp_path):
    parent = _parent()
    proof = _proof()
    root = tmp_path / "cache"
    root.mkdir()
    identity = _cache_identity(root, proof, parent)
    wrapped = C.validate_epoch0_cache_identity(
        identity,
        plan_proof=proof,
        parent=parent,
        data_attestation={"sealed": True},
        F=F,
        P=P,
    )
    assert wrapped["materialization"] == identity
    assert wrapped["authenticated_data_sha256"] == parent.data_sha256

    inherited = dict(identity)
    inherited["epoch"] = 16
    with pytest.raises(C.ExperimentalCacheError, match="epoch 0.*epoch 16"):
        C.validate_epoch0_cache_identity(
            inherited,
            plan_proof=proof,
            parent=parent,
            data_attestation={"sealed": True},
            F=F,
            P=P,
        )


def test_dry_run_record_is_write_free_and_cli_exposes_no_epoch_override(tmp_path):
    cache = tmp_path / "cache"
    record = C.dry_run_record(
        binding={"binding_sha256": "a" * 64},
        device={"backend": "cpu"},
        out_cache=cache,
    )
    assert record["event"] == "dry_run"
    assert record["writes_performed"] is False
    assert not cache.exists()
    options = C.build_parser()._option_string_actions
    assert "--epoch" not in options
    assert "--plan-samples" not in options


def test_builder_source_identity_includes_pilot_source_and_new_script():
    identity = C.source_identity()
    assert identity["experimental_pilot_source"]["source_sha256"]
    assert set(identity["files"]) == {
        "scripts/lg45_prepare_experimental_pilot_cache.py"
    }
    body = dict(identity)
    declared = body.pop("source_sha256")
    assert C.identity_sha256(body) == declared
