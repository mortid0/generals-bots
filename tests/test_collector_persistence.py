"""Cross-process and corruption tests for collector snapshot persistence."""

import hashlib
import json
import os
import subprocess
import sys
import textwrap
import zipfile
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generals.core import game
from generals.core.env import GeneralsEnv
from training import collector as R
from training import collector_persistence as CP


ROOT = Path(__file__).parents[1]


def _pool():
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    first = game.create_initial_state(grid)
    second = first._replace(
        armies=first.armies.at[0, 0].set(jnp.int32(7))
    )
    return jax.tree.map(lambda left, right: jnp.stack([left, right]), first, second)


def _snapshot(key=None):
    pool = _pool()
    env = GeneralsEnv(
        grid_dims=(4, 4),
        pool_size=2,
        truncation=20,
        build_castles=False,
        deathtouch_turn=None,
    )
    if key is None:
        key = jax.random.PRNGKey(17)
    state = R.initialize_from_pool(
        pool,
        key,
        num_envs=2,
        symmetries=jnp.array([2, 7], dtype=jnp.int32),
    )._replace(
        episode_ids=jnp.array([11, 19], dtype=jnp.int32),
        episode_steps=jnp.array([3, 5], dtype=jnp.int32),
    )
    return R.snapshot(state, pool, env), state, pool, env


def _assert_trees_equal(actual, expected):
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for actual_leaf, expected_leaf in zip(
        jax.tree.leaves(actual), jax.tree.leaves(expected)
    ):
        if jax.dtypes.issubdtype(actual_leaf.dtype, jax.dtypes.prng_key):
            actual_leaf = jax.random.key_data(actual_leaf)
            expected_leaf = jax.random.key_data(expected_leaf)
        np.testing.assert_array_equal(actual_leaf, expected_leaf)


def _read_archive(path):
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def _write_archive(path, members):
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)


def test_manifest_is_named_lossless_and_supports_typed_prng_keys(tmp_path):
    saved, state, pool, env = _snapshot(jax.random.key(17))
    path = tmp_path / "collector.snapshot"
    CP.save_snapshot(path, saved)

    with zipfile.ZipFile(path) as archive:
        manifest_payload = archive.read("manifest.json")
        manifest = json.loads(manifest_payload)
        assert archive.read("manifest.sha256").decode() == hashlib.sha256(
            manifest_payload
        ).hexdigest()
        assert manifest["format"] == CP.FORMAT_NAME
        assert manifest["format_version"] == CP.FORMAT_VERSION
        assert [leaf["name"] for leaf in manifest["leaves"]] == list(
            CP._EXPECTED_NAMES
        )
        assert all("dtype" in leaf and "shape" in leaf for leaf in manifest["leaves"])
        rng = next(
            leaf for leaf in manifest["leaves"] if leaf["name"] == "state.rng_keys"
        )
        assert rng["encoding"] == "jax_prng_key"
        assert rng["dtype"] == "key<fry>"
        assert rng["shape"] == [2]
        assert not any(name.endswith((".pkl", ".pickle")) for name in archive.namelist())

    loaded = CP.load_snapshot(path)
    restored = R.resume(loaded, pool, env)
    _assert_trees_equal(restored, state)
    assert loaded.pool_sha256 == saved.pool_sha256
    assert loaded.environment_signature == saved.environment_signature
    assert loaded.snapshot_version == saved.snapshot_version
    assert loaded.collector_state_version == saved.collector_state_version
    assert loaded.wire_abi_version == saved.wire_abi_version
    assert loaded.memory_abi_version == saved.memory_abi_version


_PROCESS_SETUP = """
import jax
import jax.numpy as jnp
import numpy as np
from generals.core import game
from generals.core.env import GeneralsEnv
from training import collector as R
from training import collector_persistence as CP

def make_objects():
    grid = jnp.zeros((4, 4), dtype=jnp.int32)
    grid = grid.at[0, 0].set(1).at[3, 3].set(2)
    first = game.create_initial_state(grid)
    second = first._replace(armies=first.armies.at[0, 0].set(jnp.int32(7)))
    pool = jax.tree.map(lambda left, right: jnp.stack([left, right]), first, second)
    env = GeneralsEnv(
        grid_dims=(4, 4), pool_size=2, truncation=20,
        build_castles=False, deathtouch_turn=None,
    )
    state = R.initialize_from_pool(
        pool, jax.random.PRNGKey(17), num_envs=2,
        symmetries=jnp.array([2, 7], dtype=jnp.int32),
    )._replace(
        episode_ids=jnp.array([11, 19], dtype=jnp.int32),
        episode_steps=jnp.array([3, 5], dtype=jnp.int32),
    )
    return pool, env, state
"""


def _run_process(program, path):
    environment = os.environ.copy()
    environment["JAX_PLATFORMS"] = "cpu"
    environment["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(program), str(path)],
        cwd=ROOT,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )


def test_save_and_validated_resume_happen_in_separate_processes(tmp_path):
    path = tmp_path / "cross-process.snapshot"
    writer = _PROCESS_SETUP + """
import sys
pool, env, state = make_objects()
CP.save_snapshot(sys.argv[1], R.snapshot(state, pool, env))
print("writer-complete")
"""
    reader = _PROCESS_SETUP + """
import sys
pool, env, expected = make_objects()
loaded = CP.load_snapshot(sys.argv[1])
actual = R.resume(loaded, pool, env)
assert loaded.pool_size == 2
for actual_leaf, expected_leaf in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
    np.testing.assert_array_equal(actual_leaf, expected_leaf)
print("reader-resumed")
"""

    written = _run_process(writer, path)
    assert written.stdout.strip() == "writer-complete"
    read = _run_process(reader, path)
    assert read.stdout.strip() == "reader-resumed"


def test_corrupt_leaf_payload_fails_closed(tmp_path):
    saved, _, _, _ = _snapshot()
    path = tmp_path / "corrupt.snapshot"
    CP.save_snapshot(path, saved)
    members = _read_archive(path)
    manifest = json.loads(members["manifest.json"])
    member = manifest["leaves"][0]["member"]
    payload = bytearray(members[member])
    payload[0] ^= 0xFF
    members[member] = bytes(payload)
    _write_archive(path, members)

    with pytest.raises(CP.SnapshotFormatError, match="checksum mismatch"):
        CP.load_snapshot(path)


def test_failed_atomic_overwrite_preserves_previous_snapshot(tmp_path, monkeypatch):
    saved, _, _, _ = _snapshot()
    path = tmp_path / "atomic.snapshot"
    CP.save_snapshot(path, saved)
    previous = path.read_bytes()

    def fail_write(*_args, **_kwargs):
        raise OSError("injected archive write failure")

    monkeypatch.setattr(CP.zipfile.ZipFile, "writestr", fail_write)
    with pytest.raises(OSError, match="injected archive write failure"):
        CP.save_snapshot(path, saved)

    assert path.read_bytes() == previous
    assert not list(tmp_path.glob(".atomic.snapshot.*.tmp"))


@pytest.mark.parametrize("field", ["format", "format_version"])
def test_unknown_container_format_fails_closed(tmp_path, field):
    saved, _, _, _ = _snapshot()
    path = tmp_path / "unknown.snapshot"
    CP.save_snapshot(path, saved)
    members = _read_archive(path)
    manifest = json.loads(members["manifest.json"])
    manifest[field] = "future-format" if field == "format" else CP.FORMAT_VERSION + 1
    members["manifest.json"] = json.dumps(
        manifest,
        allow_nan=False,
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    members["manifest.sha256"] = hashlib.sha256(
        members["manifest.json"]
    ).hexdigest().encode()
    _write_archive(path, members)

    with pytest.raises(CP.SnapshotFormatError, match="unknown|unsupported"):
        CP.load_snapshot(path)
