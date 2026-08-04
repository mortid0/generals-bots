import numpy as np
import pytest

from scripts.stage5_benchmark import desynchronized_episode_ages, truncation_pressure


def test_desynchronized_episode_ages_are_deterministic_and_partitioned():
    arguments = (1024, 64, 0.20, 400, 20260803)
    ages, exposed = desynchronized_episode_ages(*arguments)
    repeated_ages, repeated_exposed = desynchronized_episode_ages(*arguments)

    np.testing.assert_array_equal(ages, repeated_ages)
    np.testing.assert_array_equal(exposed, repeated_exposed)
    assert ages.shape == exposed.shape == (1024,)
    assert ages.dtype == np.int32
    assert exposed.dtype == np.bool_
    assert int(exposed.sum()) == round(1024 * 0.20)
    assert np.all((0 <= ages[exposed]) & (ages[exposed] < 400))
    assert np.all((0 <= ages[~exposed]) & (ages[~exposed] < 400 - 64))


@pytest.mark.parametrize("fraction, expected", [(0.0, 0), (1.0, 17)])
def test_desynchronized_episode_age_fraction_edges(fraction, expected):
    ages, exposed = desynchronized_episode_ages(17, 3, fraction, 10, -1)

    assert int(exposed.sum()) == expected
    assert np.all((0 <= ages) & (ages < 10))
    if fraction == 0.0:
        assert np.all(ages < 7)


@pytest.mark.parametrize(
    "arguments",
    [
        (0, 1, 0.2, 4, 0),
        (4, 0, 0.2, 4, 0),
        (4, 4, 0.2, 4, 0),
        (4, 1, -0.01, 4, 0),
        (4, 1, 1.01, 4, 0),
    ],
)
def test_desynchronized_episode_ages_reject_invalid_inputs(arguments):
    with pytest.raises(ValueError):
        desynchronized_episode_ages(*arguments)


def test_truncation_pressure_uses_scan_steps_and_strict_capacity_overflow():
    truncated = np.asarray(
        [
            [False, False, False, False],
            [True, False, False, False],
            [True, True, False, False],
            [True, True, True, False],
        ]
    )

    assert truncation_pressure(truncated, capacity=2) == {
        "any_truncation_step_fraction": 0.75,
        "mean_truncations_per_step": 1.5,
        "full_fallback_step_fraction": 0.25,
    }


@pytest.mark.parametrize(
    "truncated, capacity",
    [
        (np.zeros((3,), dtype=np.bool_), 1),
        (np.zeros((0, 2), dtype=np.bool_), 1),
        (np.zeros((2, 3), dtype=np.bool_), -1),
    ],
)
def test_truncation_pressure_rejects_invalid_inputs(truncated, capacity):
    with pytest.raises(ValueError):
        truncation_pressure(truncated, capacity)
