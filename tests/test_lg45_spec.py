import json
from pathlib import Path

import pytest

from training.lg45.spec import DEFAULT_SPEC, LG45Spec


ROOT = Path(__file__).resolve().parents[1]


def test_lg45_exact_parameter_and_mac_contract():
    assert DEFAULT_SPEC.parameter_count() == 45_933_583
    assert DEFAULT_SPEC.mac_count() == 3_326_498_112
    assert DEFAULT_SPEC.tokens == 57
    assert sum(DEFAULT_SPEC.parameter_ledger().values()) == DEFAULT_SPEC.parameter_count()
    assert sum(DEFAULT_SPEC.mac_ledger().values()) == DEFAULT_SPEC.mac_count()


def test_progressive_family_and_deployment_exits_share_width():
    assert DEFAULT_SPEC.parameter_count(global_blocks=3) == 15_508_495
    assert DEFAULT_SPEC.parameter_count(global_blocks=7) == 30_721_039
    assert DEFAULT_SPEC.parameter_count(global_blocks=9) == 38_327_311
    assert DEFAULT_SPEC.parameter_count(global_blocks=11) == 45_933_583
    assert DEFAULT_SPEC.mac_count(global_blocks=7) < DEFAULT_SPEC.mac_count(global_blocks=9)
    assert DEFAULT_SPEC.mac_count(global_blocks=9) < DEFAULT_SPEC.mac_count(global_blocks=11)


def test_history_capacity_and_full_horizon_variant_are_exact():
    spec = LG45Spec()

    assert spec.history_state_bytes() == 4_257_528
    assert spec.full_spatial_delta_ring_bytes() == 4_233_600
    assert spec.raw_public_frame_history_bytes() == 6_374_400
    assert spec.history_input_width == 2_400
    assert spec.aggregate_history_windows == (
        (4, 8), (8, 16), (16, 32), (32, 64),
        (64, 128), (128, 256), (256, 512), (512, 1200),
    )
    assert spec.parameter_count_for_history_size(64) == 46_113_399
    assert spec.mac_count_for_history_size(64) == 3_405_751_104
    assert spec.full_scoreboard_history_variant(hidden=192) == (
        45_933_583,
        3_326_498_112,
    )


def test_checked_in_model_config_matches_authoritative_spec():
    payload = json.loads((ROOT / "configs/lg45/model.json").read_text())
    assert payload["version"] == 2
    assert payload["actor_input"]["total_planes"] == DEFAULT_SPEC.input_planes
    assert payload["actor_input"]["spatial_delta_ring_turns"] == 1200
    assert payload["actor_input"]["recent_delta_lags"] == [0, 1, 2, 3]
    assert payload["actor_input"]["aggregate_delta_windows_half_open"] == [
        list(window) for window in DEFAULT_SPEC.aggregate_history_windows
    ]
    assert payload["actor_input"]["scoreboard_encoder"] == {
        "input": 2400,
        "hidden": 192,
        "output": 512,
        "activation": "silu",
    }
    assert payload["global"]["blocks"] == DEFAULT_SPEC.global_blocks
    assert payload["global"]["tokens"] == DEFAULT_SPEC.tokens
    assert payload["checkpoint_global_blocks"] == 11
    assert payload["one_full_parameter_tree"] is True
    assert payload["deployed_parameter_count"] == DEFAULT_SPEC.parameter_count()
    assert payload["worst_case_macs_per_reply"] == DEFAULT_SPEC.mac_count()


def test_invalid_shape_contract_is_rejected():
    with pytest.raises(ValueError, match="divisible"):
        LG45Spec(board_size=20)
    with pytest.raises(ValueError, match="cover one game"):
        LG45Spec(history_window=1199)
    with pytest.raises(ValueError, match="contiguous"):
        LG45Spec(
            aggregate_history_windows=(
                (5, 8), *DEFAULT_SPEC.aggregate_history_windows[1:]
            )
        )
    with pytest.raises(ValueError, match="outside"):
        DEFAULT_SPEC.parameter_count(global_blocks=12)
