"""Portable, exact-resume, and fail-closed Run4 checkpoint coverage."""

from __future__ import annotations

import hashlib
import json
import pickle
import zipfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training.run4 import checkpoint as K
from training.run4.config import Run4Config
from training.run4.learner import AdamState, LearnerState


def _config() -> Run4Config:
    return Run4Config(run_name="run4-checkpoint-test")


def _state(seed: int = 17):
    params = {
        "block": (
            jnp.asarray([[1.25, -2.5], [3.75, 0.5]], dtype=jnp.float32),
            jnp.asarray([7, -4], dtype=jnp.int32),
        )
    }
    zeros = jax.tree.map(
        lambda value: jnp.zeros(value.shape, dtype=jnp.float32), params
    )
    learner = LearnerState(
        online_params=params,
        ema_params=jax.tree.map(lambda value: value, params),
        optimizer=AdamState(
            count=jnp.asarray(11, dtype=jnp.int32),
            first_moment=zeros,
            second_moment=zeros,
        ),
        update_step=jnp.asarray(11, dtype=jnp.int32),
        learner_samples=jnp.asarray(123456, dtype=jnp.uint32),
        rng_key=jax.random.PRNGKey(seed),
    )
    return {
        "bf16": jnp.asarray([1.0, -0.5, 3.25], dtype=jnp.bfloat16),
        "learner": learner,
        "nested": [None, True, 19, -0.125, "run4", (jnp.asarray(False),)],
    }


def _assert_tree_exact(actual, expected) -> None:
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
    ):
        if hasattr(expected_leaf, "dtype"):
            actual_array = np.asarray(jax.device_get(actual_leaf))
            expected_array = np.asarray(jax.device_get(expected_leaf))
            assert str(actual_leaf.dtype) == str(expected_leaf.dtype)
            assert actual_array.shape == expected_array.shape
            np.testing.assert_array_equal(actual_array, expected_array)
        else:
            assert type(actual_leaf) is type(expected_leaf)
            assert actual_leaf == expected_leaf


def _read_archive(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path, "r") as archive:
        return {info.filename: archive.read(info.filename) for info in archive.infolist()}


def _write_archive(path: Path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)


def _manifest(members: dict[str, bytes]) -> dict:
    return json.loads(members[K.MANIFEST_MEMBER])


def _replace_manifest(members: dict[str, bytes], manifest: dict) -> dict[str, bytes]:
    result = dict(members)
    payload = json.dumps(
        manifest,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    result[K.MANIFEST_MEMBER] = payload
    result[K.MANIFEST_DIGEST_MEMBER] = (
        hashlib.sha256(payload).hexdigest() + "\n"
    ).encode("ascii")
    return result


def _find_node(node: dict, kind: str) -> dict:
    if node.get("kind") == kind:
        return node
    for child in node.get("children", []):
        try:
            return _find_node(child, kind)
        except LookupError:
            pass
    raise LookupError(kind)


@pytest.fixture
def checkpoint_case(tmp_path):
    path = tmp_path / "run4.checkpoint"
    state = _state()
    config = _config()
    metadata = {
        "campaign": "pilot",
        "completed_updates": 11,
        "pool": {"digest": "a" * 64, "refresh": 3},
        "tags": ["exact-resume", True, None],
    }
    digest = K.save(path, state, config, metadata=metadata)
    return path, state, config, metadata, digest


def test_nested_state_config_metadata_bf16_and_legacy_rng_round_trip_exactly(
    checkpoint_case,
):
    path, expected_state, expected_config, expected_metadata, digest = checkpoint_case
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()

    actual_state, actual_config, actual_metadata = K.load(path)
    _assert_tree_exact(actual_state, expected_state)
    assert actual_config == expected_config
    assert actual_metadata == expected_metadata
    assert str(actual_state["bf16"].dtype) == "bfloat16"

    expected_bits = jax.random.bits(
        expected_state["learner"].rng_key, shape=(16,), dtype=jnp.uint32
    )
    actual_bits = jax.random.bits(
        actual_state["learner"].rng_key, shape=(16,), dtype=jnp.uint32
    )
    np.testing.assert_array_equal(actual_bits, expected_bits)


def test_v1_checkpoint_migrates_update_clock_to_exact_learner_samples(
    checkpoint_case, tmp_path
):
    members = _read_archive(checkpoint_case[0])
    manifest = _manifest(members)
    manifest["version"] = K.LEGACY_FORMAT_VERSION
    config = manifest["config"]
    config["version"] = 1
    config.pop("reference_batch_samples")
    config.pop("eval_every_samples")
    config.pop("checkpoint_every_samples")
    config["eval_every_updates"] = 50
    config["checkpoint_every_updates"] = 10
    learner = _find_node(manifest["state"], "namedtuple")
    assert learner["type"] == "LearnerState"
    sample_index = learner["fields"].index("learner_samples")
    learner["fields"].pop(sample_index)
    removed = learner["children"].pop(sample_index)
    members.pop(removed["member"])
    path = tmp_path / "legacy-v1.checkpoint"
    _write_archive(path, _replace_manifest(members, manifest))

    state, config, _ = K.load(path)
    assert int(state["learner"].update_step) == 11
    assert int(state["learner"].learner_samples) == (
        11 * config.actor_samples_per_update
    )
    assert config.reference_batch_samples == config.actor_samples_per_update


def test_save_rejects_typed_prng_keys(tmp_path):
    state = _state()
    state["typed_key"] = jax.random.key(123)
    with pytest.raises(TypeError, match="typed PRNG keys are not supported"):
        K.save(tmp_path / "typed-key.checkpoint", state, _config())


def test_save_rejects_a_manifest_over_its_loader_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "MAX_MANIFEST_BYTES", 128)
    with pytest.raises(TypeError, match="manifest exceeds the size limit"):
        K.save(
            tmp_path / "oversize-manifest.checkpoint",
            {"literal": True},
            _config(),
            metadata={"padding": "x" * 512},
        )


def test_save_total_limit_counts_complete_npy_payloads(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "MAX_TOTAL_BYTES", 1)
    with pytest.raises(TypeError, match="total size limit"):
        K.save(
            tmp_path / "oversize-array-payload.checkpoint",
            {"scalar": jnp.asarray(1, dtype=jnp.int32)},
            _config(),
        )


def test_manifest_digest_corruption_fails_closed(checkpoint_case, tmp_path):
    members = _read_archive(checkpoint_case[0])
    manifest = _manifest(members)
    manifest["metadata"]["completed_updates"] = 12
    members[K.MANIFEST_MEMBER] = json.dumps(manifest).encode("utf-8")
    path = tmp_path / "bad-manifest-digest.checkpoint"
    _write_archive(path, members)

    with pytest.raises(K.CheckpointFormatError, match="manifest digest mismatch"):
        K.load(path)


def test_array_payload_corruption_fails_digest_validation(checkpoint_case, tmp_path):
    members = _read_archive(checkpoint_case[0])
    member = next(name for name in members if name.startswith("arrays/"))
    payload = bytearray(members[member])
    payload[-1] ^= 0x01
    members[member] = bytes(payload)
    path = tmp_path / "bad-array-payload.checkpoint"
    _write_archive(path, members)

    with pytest.raises(K.CheckpointFormatError, match="array .* metadata mismatch"):
        K.load(path)


def test_resigned_unknown_namedtuple_is_rejected(checkpoint_case, tmp_path):
    members = _read_archive(checkpoint_case[0])
    manifest = _manifest(members)
    node = _find_node(manifest["state"], "namedtuple")
    node["type"] = "UnregisteredExecutableTuple"
    path = tmp_path / "unknown-namedtuple.checkpoint"
    _write_archive(path, _replace_manifest(members, manifest))

    with pytest.raises(K.CheckpointFormatError, match="uses unknown type"):
        K.load(path)


def test_resigned_namedtuple_child_count_mismatch_is_rejected(
    checkpoint_case, tmp_path
):
    members = _read_archive(checkpoint_case[0])
    manifest = _manifest(members)
    node = _find_node(manifest["state"], "namedtuple")
    node["children"].pop()
    path = tmp_path / "namedtuple-child-count.checkpoint"
    _write_archive(path, _replace_manifest(members, manifest))

    with pytest.raises(K.CheckpointFormatError, match="child count mismatch"):
        K.load(path)


def test_unreferenced_pickle_member_is_rejected_without_execution(
    checkpoint_case, tmp_path
):
    sentinel = tmp_path / "pickle-executed"

    class PicklePayload:
        def __reduce__(self):
            return (Path.write_text, (sentinel, "unsafe"))

    members = _read_archive(checkpoint_case[0])
    members["unreferenced.pkl"] = pickle.dumps(PicklePayload())
    path = tmp_path / "unexpected-pickle.checkpoint"
    _write_archive(path, members)

    with pytest.raises(K.CheckpointFormatError, match="unexpected ZIP members"):
        K.load(path)
    assert not sentinel.exists()


def test_atomic_overwrite_succeeds(tmp_path):
    path = tmp_path / "atomic.checkpoint"
    K.save(path, _state(1), _config(), metadata={"generation": 1})
    first = path.read_bytes()
    K.save(path, _state(2), _config(), metadata={"generation": 2})
    second = path.read_bytes()

    assert second != first
    state, _, metadata = K.load(path)
    assert metadata == {"generation": 2}
    np.testing.assert_array_equal(state["learner"].rng_key, jax.random.PRNGKey(2))
    assert not list(tmp_path.glob(".atomic.checkpoint.*.tmp"))


def test_failed_atomic_overwrite_preserves_previous_checkpoint(
    tmp_path, monkeypatch
):
    path = tmp_path / "preserved.checkpoint"
    K.save(path, _state(3), _config(), metadata={"generation": 3})
    before = path.read_bytes()

    def fail_replace(source, destination):
        raise OSError("injected checkpoint replace failure")

    monkeypatch.setattr(K.os, "replace", fail_replace)
    with pytest.raises(OSError, match="injected checkpoint replace failure"):
        K.save(path, _state(4), _config(), metadata={"generation": 4})

    assert path.read_bytes() == before
    state, _, metadata = K.load(path)
    assert metadata == {"generation": 3}
    np.testing.assert_array_equal(state["learner"].rng_key, jax.random.PRNGKey(3))
    assert not list(tmp_path.glob(".preserved.checkpoint.*.tmp"))
