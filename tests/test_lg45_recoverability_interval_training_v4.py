"""CPU/JAX loss, gradient, masking, and BC composition tests for interval-v4."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from training.lg45 import corpus_v2_recoverability_interval_v4 as I4
from training.lg45 import recoverability_interval_training_v4 as T4


def _targets(lower, upper, valid) -> T4.IntervalTargets:
    return T4.IntervalTargets(
        lower=jnp.asarray(lower, jnp.int32),
        upper=jnp.asarray(upper, jnp.int32),
        valid=jnp.asarray(valid, jnp.bool_),
    )


def test_jax_collapsed_interval_has_exact_scalar_ce_and_gradient_parity():
    logits = jnp.linspace(-1.5, 1.5, T4.ORDINAL_CLASS_COUNT, dtype=jnp.float32)[None]
    target = _targets([7], [7], [True])
    loss = T4.interval_ordinal_loss(logits, target)
    reference = -jax.nn.log_softmax(logits, axis=-1)[0, 8]
    np.testing.assert_allclose(loss.mean, reference, rtol=1e-6, atol=1e-6)
    assert int(loss.count) == 1

    gradient = jax.grad(lambda value: T4.interval_ordinal_loss(value, target).mean)(logits)
    expected = jax.nn.softmax(logits, axis=-1)
    expected = expected.at[0, 8].add(-1.0)
    np.testing.assert_allclose(gradient, expected, rtol=2e-6, atol=2e-6)


def test_jax_interval_gradient_uses_conditional_summed_mass():
    logits = jnp.linspace(-0.8, 0.9, T4.ORDINAL_CLASS_COUNT, dtype=jnp.float32)[None]
    target = _targets([-1], [2], [True])  # classes 0..3 inclusive
    loss = T4.interval_ordinal_loss(logits, target)
    probability = jax.nn.softmax(logits, axis=-1)
    expected_loss = -jnp.log(jnp.sum(probability[0, :4]))
    np.testing.assert_allclose(loss.mean, expected_loss, rtol=2e-6, atol=2e-6)

    gradient = jax.grad(lambda value: T4.interval_ordinal_loss(value, target).mean)(logits)
    conditional = probability[0, :4] / jnp.sum(probability[0, :4])
    expected = probability.at[0, :4].add(-conditional)
    np.testing.assert_allclose(gradient, expected, rtol=3e-6, atol=3e-6)
    np.testing.assert_allclose(jnp.sum(gradient), 0.0, atol=2e-6)


def test_invalid_mask_has_zero_loss_and_gradient_even_with_nonsense_bounds():
    logits = jnp.zeros((2, T4.ORDINAL_CLASS_COUNT), dtype=jnp.float32)
    targets = _targets(
        [0, np.iinfo(np.int32).min],
        [0, np.iinfo(np.int32).max],
        [True, False],
    )
    compiled = jax.jit(T4.interval_ordinal_loss)(logits, targets)
    assert int(compiled.count) == 1
    assert int(compiled.contract_invalid_count) == 0
    assert bool(jnp.isfinite(compiled.mean))
    gradient = jax.grad(lambda value: T4.interval_ordinal_loss(value, targets).mean)(logits)
    np.testing.assert_array_equal(np.asarray(gradient[1]), np.zeros(T4.ORDINAL_CLASS_COUNT))

    malformed = _targets(
        [np.iinfo(np.int32).min], [np.iinfo(np.int32).max], [True]
    )
    failed = T4.interval_ordinal_loss(logits[:1], malformed)
    assert int(failed.contract_invalid_count) == 1
    assert bool(jnp.isnan(failed.mean))


def test_sidecar_adapter_checks_exact_collapse_and_composes_with_bc_scalar():
    arrays = {
        "latest_recoverable_tick_lower": np.asarray([[2, -1]], dtype=np.int16),
        "latest_recoverable_tick_upper": np.asarray([[4, -1]], dtype=np.int16),
        "recoverability_suffix_integrity_valid": np.asarray([[1, 0]], dtype=np.uint8),
        "latest_recoverable_tick_exact": np.asarray([[-1, -1]], dtype=np.int16),
        "latest_recoverable_tick_exact_valid": np.asarray([[0, 0]], dtype=np.uint8),
    }
    targets = T4.targets_from_validated_sidecar(arrays)
    logits = jnp.zeros((2, T4.ORDINAL_CLASS_COUNT), dtype=jnp.float32)
    config = T4.IntervalTrainingConfig(coefficient=0.25)
    combined = T4.augment_bc_objective(jnp.float32(3.0), logits, targets, config)
    assert combined.bc == pytest.approx(3.0)
    assert combined.total == pytest.approx(3.0 + 0.25 * float(combined.interval.mean))
    assert config.descriptor()["actor_abi_changed"] is False
    assert "recoverability_suffix_integrity_valid" in config.descriptor()["target_members"]

    tampered = dict(arrays)
    tampered["latest_recoverable_tick_exact"] = np.asarray([[3, -1]], dtype=np.int16)
    tampered["latest_recoverable_tick_exact_valid"] = np.asarray([[1, 0]], dtype=np.uint8)
    with pytest.raises(
        T4.RecoverabilityTrainingV4Error, match="exact_valid|valid collapse"
    ):
        T4.targets_from_validated_sidecar(tampered)

    missing_exact = dict(arrays)
    missing_exact["latest_recoverable_tick_lower"] = np.asarray(
        [[2, -1]], dtype=np.int16
    )
    missing_exact["latest_recoverable_tick_upper"] = np.asarray(
        [[2, -1]], dtype=np.int16
    )
    with pytest.raises(T4.RecoverabilityTrainingV4Error, match="iff"):
        T4.targets_from_validated_sidecar(missing_exact)


def test_randomized_jax_matches_numpy_for_masked_noncollapsed_loss_and_gradient():
    rng = np.random.default_rng(20260814)
    rows = 9
    logits = rng.normal(size=(rows, T4.ORDINAL_CLASS_COUNT)).astype(np.float32)
    lower = rng.integers(-1, 900, size=(rows,), dtype=np.int32)
    widths = rng.integers(1, 200, size=(rows,), dtype=np.int32)
    upper = np.minimum(lower + widths, T4.ORDINAL_CLASS_COUNT - 2).astype(
        np.int32
    )
    valid = np.asarray([1, 0, 1, 1, 0, 1, 1, 0, 1], dtype=np.uint8)
    lower[1] = np.iinfo(np.int32).min
    upper[1] = np.iinfo(np.int32).max
    lower[4] = np.iinfo(np.int32).max
    upper[4] = np.iinfo(np.int32).min

    numpy_losses = I4.interval_ordinal_nll(
        logits, lower, upper, valid=valid, reduction="none"
    )
    targets = _targets(lower, upper, valid)
    jax_loss = jax.jit(T4.interval_ordinal_loss)(jnp.asarray(logits), targets)
    np.testing.assert_allclose(
        jax_loss.total, numpy_losses.sum(), rtol=2e-5, atol=2e-5
    )
    np.testing.assert_allclose(
        jax_loss.mean,
        numpy_losses.sum() / int(valid.sum()),
        rtol=2e-5,
        atol=2e-5,
    )

    gradient = np.asarray(
        jax.grad(lambda value: T4.interval_ordinal_loss(value, targets).mean)(
            jnp.asarray(logits)
        )
    )
    shifted = logits.astype(np.float64) - logits.max(axis=1, keepdims=True)
    probability = np.exp(shifted)
    probability /= probability.sum(axis=1, keepdims=True)
    expected = np.zeros_like(probability)
    count = int(valid.sum())
    for row in np.flatnonzero(valid):
        first = int(lower[row]) + 1
        stop = int(upper[row]) + 2
        expected[row] = probability[row]
        interval = probability[row, first:stop]
        expected[row, first:stop] -= interval / interval.sum()
    expected /= count
    np.testing.assert_allclose(gradient, expected, rtol=3e-5, atol=3e-6)
    np.testing.assert_array_equal(gradient[valid == 0], 0.0)
