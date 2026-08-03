"""Acceptance tests for the Stage 3 JAX/C++ actor parity fixture."""

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import stage3_golden
from training import network as N
from training import policy as P
from training.actor_golden import (
    canonical_spec,
    materialize_golden,
    parse_golden,
    serialize_golden,
)

FIXTURE = Path(__file__).parent / "goldens" / "stage3_actor_v1.txt"
RELU_SITES = (
    "scalar.hidden",
    "scalar.out",
    "stem",
    *(
        name
        for block_index in range(6)
        for name in (
            f"block{block_index + 1}.film",
            f"block{block_index + 1}.residual",
        )
    ),
    "type.hidden",
)


def _without_biases(params):
    if isinstance(params, dict):
        return {
            key: (
                jnp.zeros_like(value)
                if key == "b"
                else _without_biases(value)
            )
            for key, value in params.items()
        }
    if isinstance(params, list):
        return [_without_biases(value) for value in params]
    return params


def _with_film_halves_swapped(params):
    mutated = jax.tree.map(lambda value: value, params)
    for block in mutated["blocks"]:
        film = block["film"]
        film["w"] = jnp.concatenate([film["w"][48:], film["w"][:48]])
        film["b"] = jnp.concatenate([film["b"][48:], film["b"][:48]])
    return mutated


def _with_move_channels_reversed(params):
    mutated = jax.tree.map(lambda value: value, params)
    mutated["move_head"]["w"] = mutated["move_head"]["w"][::-1]
    mutated["move_head"]["b"] = mutated["move_head"]["b"][::-1]
    return mutated


def _with_move_and_build_heads_swapped(params):
    mutated = jax.tree.map(lambda value: value, params)
    move_w = mutated["move_head"]["w"]
    move_b = mutated["move_head"]["b"]
    build_w = mutated["build_head"]["w"]
    build_b = mutated["build_head"]["b"]
    mutated["move_head"] = {
        "w": jnp.broadcast_to(build_w, move_w.shape),
        "b": jnp.broadcast_to(build_b, move_b.shape),
    }
    mutated["build_head"] = {
        "w": move_w[:1],
        "b": move_b[:1],
    }
    return mutated


def _swap_pool_mean_max_halves(monkeypatch):
    original = N._masked_pool_stats

    def swapped(*args):
        pooled = original(*args)
        return jnp.concatenate([pooled[N.CHANNELS :], pooled[: N.CHANNELS]])

    monkeypatch.setattr(N, "_masked_pool_stats", swapped)


def _swap_move_build_summary_blocks(monkeypatch):
    original = N._masked_summaries

    def swapped(*args):
        summaries = original(*args)
        midpoint = N.NUM_HEAD_SUMMARIES // 2
        return jnp.concatenate([summaries[midpoint:], summaries[:midpoint]])

    monkeypatch.setattr(N, "_masked_summaries", swapped)


def _use_wrong_log_count_denominator(monkeypatch):
    monkeypatch.setattr(N, "COUNT_LOG_DENOMINATOR", 2.0)


def _use_log_instead_of_log1p(monkeypatch):
    monkeypatch.setattr(N.jnp, "log1p", N.jnp.log)


def _actor_forward_with_pool_before_residual_relu(
    params, inputs, moved_pool_blocks
):
    """Model the port error that moves selected pool additions inside ReLU."""
    scalar_embedding = N._scalar_embedding(params["scalar_mlp"], inputs.scalars)
    x = jax.nn.relu(N._conv(params["stem"], inputs.planes))

    for block_index, block in enumerate(params["blocks"]):
        hidden = N._conv(
            block["conv1"], x, dilation=N.DILATIONS[block_index]
        )
        hidden = jax.nn.relu(N._film(block["film"], scalar_embedding, hidden))
        hidden = N._conv(
            block["conv2"], hidden, dilation=N.DILATIONS[block_index]
        )
        residual = x + hidden
        activated = jax.nn.relu(residual)
        if "pool" not in block:
            x = activated
            continue
        pooled = N._masked_pool_stats(activated, inputs.active)
        broadcast = N._linear(block["pool"], pooled)[:, None, None]
        if block_index in moved_pool_blocks:
            x = jax.nn.relu(residual + broadcast)
        else:
            x = activated + broadcast

    move_logits = N._conv(params["move_head"], x)
    build_logits = N._conv(params["build_head"], x)[0]
    summaries = N._masked_summaries(
        move_logits,
        build_logits,
        inputs.move_mask8 & inputs.active[None, :, :],
        inputs.build_mask & inputs.active,
    )
    type_input = jnp.concatenate(
        [
            N._masked_pool_stats(x, inputs.active),
            scalar_embedding,
            summaries,
        ]
    )
    type_hidden = jax.nn.relu(N._linear(params["type_mlp"]["hidden"], type_input))
    type_logits = N._linear(params["type_mlp"]["out"], type_hidden)
    return N.ActorOutputs(move_logits, build_logits, type_logits)


def test_committed_stage3_golden_is_canonical_and_matches_forward():
    raw = FIXTURE.read_bytes()
    text = raw.decode("ascii")
    spec = parse_golden(text)
    assert serialize_golden(spec) == text
    assert raw == stage3_golden.canonical_bytes()
    assert spec == canonical_spec()

    values = materialize_golden(spec)
    actual = N.actor_forward(values.params, values.inputs)
    for observed, expected in zip(actual, values.expected):
        np.testing.assert_array_equal(observed, expected)

    assert int(values.inputs.active.sum()) == 18 * 20
    assert not bool(values.inputs.active[0, 0])
    assert bool(values.inputs.active[20, 20])
    assert int(values.inputs.move_mask8.sum()) == 31
    assert int(values.inputs.build_mask.sum()) == 31
    assert not bool(
        values.inputs.move_mask8[:, ~values.inputs.active].any()
    )
    assert not bool(values.inputs.build_mask[~values.inputs.active].any())

    distribution = P.make_dist(
        actual, values.inputs.move_mask8, values.inputs.build_mask
    )
    assert bool(jnp.all(jnp.isfinite(distribution.type_logp)))
    assert bool(jnp.all(jnp.isfinite(P.entropies(distribution))))


def test_fixture_defines_complete_float32_tree_and_exercises_locked_paths(
    monkeypatch,
):
    spec = parse_golden(FIXTURE.read_text(encoding="ascii"))
    values = materialize_golden(spec)
    named = dict(N.named_parameters(values.params))
    assert len(named) == 56
    assert all(np.asarray(value).dtype == np.float32 for value in named.values())
    assert len(spec.parameter_sets) == 148

    touched = {name for name, _, _ in spec.parameter_sets}
    for name in (
        "stem",
        "scalar_mlp.hidden",
        "scalar_mlp.out",
        "move_head",
        "build_head",
        "type_mlp.hidden",
        "type_mlp.out",
    ):
        assert f"{name}.w" in touched
        assert f"{name}.b" in touched
    for block_index in range(6):
        for name in ("conv1", "conv2", "film"):
            assert f"blocks.{block_index}.{name}.w" in touched
            assert f"blocks.{block_index}.{name}.b" in touched
    for block_index in N.POOL_BLOCKS:
        assert f"blocks.{block_index}.pool.w" in touched
        assert f"blocks.{block_index}.pool.b" in touched

    nonzero = sum(int(jnp.count_nonzero(value)) for value in named.values())
    assert nonzero == len(spec.parameter_sets)
    assert all(
        bool(jnp.all(jnp.isfinite(leaf)))
        for leaf in jax.tree.leaves(values.params)
    )

    pool_calls = []
    original_pool = N._masked_pool_stats

    def record_pool(*args):
        pooled = original_pool(*args)
        pool_calls.append(pooled)
        return pooled

    monkeypatch.setattr(N, "_masked_pool_stats", record_pool)
    actual = N.actor_forward(values.params, values.inputs)
    assert len(pool_calls) == 4
    final_pool = pool_calls[-1]
    assert float(final_pool[1]) == 19.0
    assert float(final_pool[49]) == 20.0
    np.testing.assert_array_equal(
        final_pool[jnp.asarray([2, 3, 4, 5, 6, 7, 50])],
        np.asarray([0, 0, 0, 0, -1, 2, 0], dtype=np.float32),
    )

    summaries = N._masked_summaries(
        actual.move_logits,
        actual.build_logits,
        values.inputs.move_mask8,
        values.inputs.build_mask,
    )
    np.testing.assert_array_equal(
        summaries,
        np.asarray(
            [290137, 72541, 1, 1, 145161, 145161, 1, 1],
            dtype=np.float32,
        ),
    )
    expected_type_weights = {
        1: 512.0,
        2: 4096.0,
        3: 16384.0,
        4: 32768.0,
        5: 65536.0,
        6: 131072.0,
        7: 262144.0,
        49: 1024.0,
        50: 8192.0,
        96: 256.0,
        97: 2048.0,
        128: 1.0,
        129: 2.0,
        130: 16.0,
        131: 32.0,
        132: 4.0,
        133: 8.0,
        134: 64.0,
        135: 128.0,
    }
    type_weights = np.asarray(values.params["type_mlp"]["hidden"]["w"][0])
    assert set(np.flatnonzero(type_weights)) == set(expected_type_weights)
    for index, expected in expected_type_weights.items():
        assert float(type_weights[index]) == expected
    assert len(set(expected_type_weights.values())) == len(expected_type_weights)


@pytest.mark.parametrize(
    ("mutation", "changed_outputs"),
    [
        (_without_biases, (0, 1, 2)),
        (_with_film_halves_swapped, (0, 1, 2)),
        (_with_move_channels_reversed, (0,)),
        (_with_move_and_build_heads_swapped, (0, 1)),
    ],
    ids=["no_bias", "film_halves", "move_order", "head_order"],
)
def test_fixture_detects_plausible_cpp_port_mutations(mutation, changed_outputs):
    values = materialize_golden(
        parse_golden(FIXTURE.read_text(encoding="ascii"))
    )
    mutated = N.actor_forward(mutation(values.params), values.inputs)
    for output_index in changed_outputs:
        assert not np.array_equal(
            np.asarray(mutated[output_index]),
            np.asarray(values.expected[output_index]),
        )


@pytest.mark.parametrize(
    "mutation",
    [
        _swap_move_build_summary_blocks,
        _swap_pool_mean_max_halves,
        _use_wrong_log_count_denominator,
        _use_log_instead_of_log1p,
    ],
    ids=["summary_order", "pool_order", "count_denominator", "log_not_log1p"],
)
def test_fixture_detects_type_input_code_mutations(monkeypatch, mutation):
    values = materialize_golden(
        parse_golden(FIXTURE.read_text(encoding="ascii"))
    )
    mutation(monkeypatch)
    mutated = N.actor_forward(values.params, values.inputs)
    np.testing.assert_array_equal(mutated.move_logits, values.expected.move_logits)
    np.testing.assert_array_equal(
        mutated.build_logits, values.expected.build_logits
    )
    assert not np.array_equal(mutated.type_logits, values.expected.type_logits)


def test_fixture_clips_negative_values_at_all_16_relu_sites(monkeypatch):
    values = materialize_golden(
        parse_golden(FIXTURE.read_text(encoding="ascii"))
    )
    original = N.jax.nn.relu
    preactivation_minima = []

    def recording_relu(value):
        preactivation_minima.append(float(jnp.min(value)))
        return original(value)

    monkeypatch.setattr(N.jax.nn, "relu", recording_relu)
    actual = N.actor_forward(values.params, values.inputs)
    for observed, expected in zip(actual, values.expected):
        np.testing.assert_array_equal(observed, expected)
    assert len(preactivation_minima) == len(RELU_SITES) == 16
    assert all(value < 0.0 for value in preactivation_minima), dict(
        zip(RELU_SITES, preactivation_minima)
    )


@pytest.mark.parametrize(
    "omitted_index",
    [*range(len(RELU_SITES)), None],
    ids=[*RELU_SITES, "all"],
)
def test_fixture_detects_each_relu_omission(monkeypatch, omitted_index):
    values = materialize_golden(
        parse_golden(FIXTURE.read_text(encoding="ascii"))
    )
    original = N.jax.nn.relu
    calls = []

    def selectively_omitted_relu(value):
        call_index = len(calls)
        calls.append(call_index)
        if omitted_index is None or call_index == omitted_index:
            return value
        return original(value)

    monkeypatch.setattr(N.jax.nn, "relu", selectively_omitted_relu)
    mutated = N.actor_forward(values.params, values.inputs)
    assert len(calls) == len(RELU_SITES) == 16
    assert not np.array_equal(mutated.type_logits, values.expected.type_logits)


@pytest.mark.parametrize(
    "moved_pool_blocks",
    [(1,), (3,), (5,), N.POOL_BLOCKS],
    ids=["block2", "block4", "block6", "all"],
)
def test_fixture_detects_pool_injection_before_residual_relu(moved_pool_blocks):
    values = materialize_golden(
        parse_golden(FIXTURE.read_text(encoding="ascii"))
    )
    mutated = _actor_forward_with_pool_before_residual_relu(
        values.params, values.inputs, frozenset(moved_pool_blocks)
    )
    np.testing.assert_array_equal(mutated.move_logits, values.expected.move_logits)
    np.testing.assert_array_equal(
        mutated.build_logits, values.expected.build_logits
    )
    assert not np.array_equal(mutated.type_logits, values.expected.type_logits)


@pytest.mark.parametrize(
    ("line", "replacement", "message"),
    [
        (
            "STAGE3_ACTOR_GOLDEN 2",
            "STAGE3_ACTOR_GOLDEN 99",
            "STAGE3_ACTOR_GOLDEN mismatch",
        ),
        (
            "WIRE_ABI_VERSION 1",
            "WIRE_ABI_VERSION 99",
            "WIRE_ABI_VERSION mismatch",
        ),
        (
            "MEMORY_ABI_VERSION 1",
            "MEMORY_ABI_VERSION 99",
            "MEMORY_ABI_VERSION mismatch",
        ),
        (
            "CHANNEL_ABI_VERSION 1",
            "CHANNEL_ABI_VERSION 99",
            "CHANNEL_ABI_VERSION mismatch",
        ),
        (
            "SCALAR_ABI_VERSION 1",
            "SCALAR_ABI_VERSION 99",
            "SCALAR_ABI_VERSION mismatch",
        ),
        (
            "ACTION_ABI_VERSION 1",
            "ACTION_ABI_VERSION 99",
            "ACTION_ABI_VERSION mismatch",
        ),
        (
            "WEIGHT_ABI_VERSION 1",
            "WEIGHT_ABI_VERSION 99",
            "WEIGHT_ABI_VERSION mismatch",
        ),
        (
            "INITIALIZATION_VERSION 2",
            "INITIALIZATION_VERSION 99",
            "INITIALIZATION_VERSION mismatch",
        ),
        (
            "BOARD_SIZE 21",
            "BOARD_SIZE 20",
            "BOARD_SIZE mismatch",
        ),
    ],
)
def test_fixture_rejects_incompatible_versions(line, replacement, message):
    raw = FIXTURE.read_text(encoding="ascii").replace(line, replacement, 1)
    with pytest.raises(ValueError, match=message):
        parse_golden(raw)


def test_fixture_rejects_unknown_duplicate_and_out_of_range_parameters():
    raw = FIXTURE.read_text(encoding="ascii")
    unknown = raw.replace(
        "PARAMETER_SET stem.w 4 1",
        "PARAMETER_SET missing.w 4 1",
        1,
    )
    with pytest.raises(ValueError, match="unknown parameter"):
        parse_golden(unknown)

    duplicate = raw.replace(
        "PARAMETER_SET stem.w 4 1",
        "PARAMETER_SET stem.w 4 1\nPARAMETER_SET stem.w 4 1",
        1,
    ).replace("PARAMETER_SET_COUNT 148", "PARAMETER_SET_COUNT 149", 1)
    with pytest.raises(ValueError, match="duplicate PARAMETER_SET"):
        parse_golden(duplicate)

    out_of_range = raw.replace(
        "PARAMETER_SET stem.w 4 1",
        "PARAMETER_SET stem.w 999999 1",
        1,
    )
    with pytest.raises(ValueError, match="out of range"):
        parse_golden(out_of_range)


def test_fixture_rejects_conditional_masks_outside_active_rectangle():
    raw = FIXTURE.read_text(encoding="ascii")
    move_outside = raw.replace("MOVE_MASK 0 3 1", "MOVE_MASK 0 0 0", 1)
    with pytest.raises(ValueError, match="MOVE_MASK outside ACTIVE_RECT"):
        parse_golden(move_outside)

    build_outside = raw.replace("BUILD_MASK 3 1", "BUILD_MASK 0 0", 1)
    with pytest.raises(ValueError, match="BUILD_MASK outside ACTIVE_RECT"):
        parse_golden(build_outside)


def test_fixture_rejects_incomplete_or_reordered_move_expectations():
    raw = FIXTURE.read_text(encoding="ascii")
    incomplete = raw.replace("EXPECTED_MOVE_COUNT 8", "EXPECTED_MOVE_COUNT 7", 1)
    with pytest.raises(ValueError, match="EXPECTED_MOVE_COUNT must be 8"):
        parse_golden(incomplete)

    reordered = raw.replace(
        "EXPECTED_MOVE 0 36275 35546",
        "EXPECTED_MOVE 7 36275 35546",
        1,
    )
    with pytest.raises(ValueError, match="channels must be ordered"):
        parse_golden(reordered)

    canonical = canonical_spec()
    programmatic = replace(canonical, expected_move=canonical.expected_move[:-1])
    with pytest.raises(ValueError, match="expected_move must contain 8 channels"):
        materialize_golden(programmatic)


def test_generator_check_mode_reports_digest_and_detects_drift(
    tmp_path, capsys
):
    output = tmp_path / "golden.txt"
    canonical = stage3_golden.canonical_bytes()
    output.write_bytes(canonical)
    assert stage3_golden.main(["--output", str(output), "--check"]) == 0
    captured = capsys.readouterr()
    assert "verified" in captured.out
    assert f"sha256={stage3_golden._digest(canonical)}" in captured.out

    output.write_bytes(canonical + b"\n")
    assert stage3_golden.main(["--output", str(output), "--check"]) == 1
    assert "stale Stage 3 golden" in capsys.readouterr().err

    missing = tmp_path / "missing.txt"
    assert stage3_golden.main(["--output", str(missing), "--check"]) == 1
    assert "missing Stage 3 golden" in capsys.readouterr().err
