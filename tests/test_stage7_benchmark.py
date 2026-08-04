"""Regression coverage for the enabled Stage 7 benchmark surface."""

from scripts import stage6_benchmark as B


def test_stage7_benchmark_mode_is_explicit_and_defaults_off():
    assert B.parse_args([]).stage7_curriculum is False

    args = B.parse_args(["--stage7-curriculum"])

    assert args.stage7_curriculum is True
    assert args.batch_size == B.DEFAULT_BATCH_SIZE
    assert args.rollout_length == B.DEFAULT_ROLLOUT_LENGTH
