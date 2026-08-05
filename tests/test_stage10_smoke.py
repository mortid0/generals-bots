"""Stage 10 bounded synthetic contract smoke."""
from scripts import stage10_smoke as S


def test_stage10_smoke_contracts_pass_and_quick_cannot_promote():
    result = S.run_smoke()
    assert result["kind"] == "synthetic_contract_smoke"
    assert result["population"]["category_lane_counts"] == {
        "latest": 666,
        "historical": 256,
        "scripted": 102,
    }
    assert result["hard_state"]["state_bit_exact"]
    assert result["learner"]["masked_values"] == [0.0, -1.0, 1.0]
    assert result["promotion"]["full_contract_passed"]
    assert not result["promotion"]["quick_can_promote"]
    assert result["passed"]
