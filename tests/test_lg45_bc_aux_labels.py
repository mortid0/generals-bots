from __future__ import annotations

import numpy as np
import pytest

import jax.numpy as jnp

from generals.core import game
from training import policy as P
from training.lg45 import bc_aux_labels as AL


def test_visibility_replica_matches_engine_exactly():
    rng = np.random.default_rng(20260815)
    for _ in range(60):
        height = int(rng.integers(1, 22))
        width = int(rng.integers(1, 22))
        mine = rng.random((height, width)) < 0.15
        expected = np.asarray(game.get_visibility(jnp.asarray(mine)))
        assert np.array_equal(AL._visible(mine), expected.astype(bool))


def _compact(height=5, width=5, ticks=8):
    owners = np.full((ticks, height, width), -1, np.int8)
    armies = np.zeros((ticks, height, width), np.int32)
    mountains = np.zeros((height, width), bool)
    mountains[2, 2] = True
    # Seat 0 general at (0, 0); seat 1 general at (4, 4).
    owners[:, 0, 0] = 0
    owners[:, 4, 4] = 1
    armies[:, 0, 0] = 5
    armies[:, 4, 4] = 9
    # A hidden neutral garrison far from seat 0.
    armies[:, 4, 0] = 12
    # Seat 1 owns a mobile stack that approaches seat 0 over time.
    owners[:, 3, 4] = 1
    armies[:, 3, 4] = 7
    actions = np.zeros((ticks, 2, 5), np.int32)
    actions[..., 0] = P.ENGINE_KIND_PASS
    # Seat 0 moves right from (0,0) at tick 1, then continues from (0,1).
    actions[1, 0] = (P.ENGINE_KIND_MOVE, 0, 0, 3, 0)
    actions[2, 0] = (P.ENGINE_KIND_MOVE, 0, 1, 3, 0)
    # Seat 0 moves at tick 3 but does NOT continue at tick 4.
    actions[3, 0] = (P.ENGINE_KIND_MOVE, 0, 0, 3, 0)
    actions[4, 0] = (P.ENGINE_KIND_PASS, 0, 0, 0, 0)
    # Opponent builds at (4, 3) on tick 1.
    actions[1, 1] = (P.ENGINE_KIND_BUILD, 4, 3, 0, 0)
    # Seat 0 moves at the last pre-terminal tick: successor row is terminal.
    actions[ticks - 2, 0] = (P.ENGINE_KIND_MOVE, 0, 0, 3, 0)
    # Seat 0 loses its general cell at tick 5.
    owners[5:, 0, 0] = 1
    labelled = np.ones((ticks, 2), bool)
    labelled[-1] = False
    return {
        "version": 1,
        "height": height,
        "width": width,
        "players": ["alpha", "beta"],
        "winner": 1,
        "armies": armies,
        "owners": owners,
        "mountains": mountains,
        "generals": np.asarray(((0, 0), (4, 4)), np.int32),
        "castle_builds": np.empty((0, 5), np.int32),
        "actions": actions,
        "labelled": labelled,
    }


def test_targets_cover_canvas_with_padding_masked_out():
    compact = _compact()
    targets = AL.compute_aux_targets(compact, 0, [1])
    AL.validate_aux_targets(targets, 1)
    for name, (tail, _) in AL.AUX_TARGET_FIELDS.items():
        assert targets[name].shape == (1, *tail)
    # Nothing outside the native 5x5 board may be masked in or labeled.
    assert not targets["aux_hidden_mask"][0, 5:, :].any()
    assert not targets["aux_hidden_mask"][0, :, 5:].any()
    assert not targets["aux_next_army_delta_mask"][0, 5:, :].any()
    assert not targets["aux_enemy_general"][0, 5:, :].any()
    # The enemy general one-hot sits at its native canvas coordinates.
    assert targets["aux_enemy_general"][0, 4, 4]
    assert targets["aux_enemy_general"][0].sum() == 1


def test_hidden_belief_targets_respect_fog_and_mountains():
    compact = _compact()
    targets = AL.compute_aux_targets(compact, 0, [1])
    hidden = targets["aux_hidden_mask"][0]
    # Cells adjacent to seat 0's single owned cell are visible.
    assert not hidden[0, 0] and not hidden[1, 1]
    # The far corner garrison is hidden; the mountain is never supervised.
    assert hidden[4, 0]
    assert not hidden[2, 2]
    # Hidden owner classes: enemy stack cells are class 2, neutral 0.
    assert targets["aux_hidden_owner"][0, 4, 4] == 2
    assert targets["aux_hidden_owner"][0, 4, 0] == 0
    # log2 bin of the 12-army garrison: ceil(log2(13)) = 4.
    assert targets["aux_hidden_army"][0, 4, 0] == 4


def test_opponent_action_targets():
    compact = _compact()
    targets = AL.compute_aux_targets(compact, 0, [1, 2])
    # Tick 1: opponent builds at (4, 3).
    assert targets["aux_opponent_type"][0] == P.TYPE_BUILD
    assert targets["aux_opponent_cell_valid"][0]
    assert targets["aux_opponent_cell"][0, 4, 3]
    # Tick 2: opponent passes; the cell head has no target.
    assert targets["aux_opponent_type"][1] == P.TYPE_PASS
    assert not targets["aux_opponent_cell_valid"][1]
    assert not targets["aux_opponent_cell"][1].any()


def test_capture_horizon_and_threat_geometry():
    compact = _compact()
    targets = AL.compute_aux_targets(compact, 0, [1])
    # Own general flips at tick 5, so the horizon from tick 1 is 4 turns.
    assert targets["aux_capture_horizon"][0] == int(
        np.searchsorted(AL.HORIZON_BIN_EDGES, 4, side="left")
    )
    # Nearest mobile enemy mass: stacks at (3,4)/(4,4); four-neighbour BFS
    # around the (2,2) mountain gives distance 7 to (0,0).
    assert targets["aux_hostile_arrival"][0] == int(
        np.searchsorted(AL.HORIZON_BIN_EDGES, 7, side="left")
    )
    # Seat 0 has 4 returnable mass (5-1 at the general, distance 0 < 7).
    assert targets["aux_returnable_mass"][0] == 3  # ceil(log2(5)) = 3
    # Strongest arriving enemy stack is 9-1=8; margin 8-4=4 -> bin 8+3.
    assert targets["aux_attack_margin"][0] == AL.MARGIN_BINS // 2 + 3
    # Seat 0's counter-attack needs 8 turns to (4,4) while the enemy needs
    # only 7 to (0,0): the hostile mass arrives strictly sooner.
    assert targets["aux_attack_defense"][0] == 2


def test_stack_continuation_and_terminal_guard():
    compact = _compact()
    ticks = len(compact["armies"])
    targets = AL.compute_aux_targets(compact, 0, [1, 3, ticks - 2])
    # Tick 1 -> tick 2 continues the same stack (destination (0,1) source).
    assert targets["aux_stack_continuation_valid"][0]
    assert targets["aux_stack_continuation"][0] == 1
    # Tick 3 -> tick 4 is a pass: valid but not continuing.
    assert targets["aux_stack_continuation_valid"][1]
    assert targets["aux_stack_continuation"][1] == 0
    # The final pre-terminal tick has no defined successor action row.
    assert not targets["aux_stack_continuation_valid"][2]


def test_next_observation_targets():
    compact = _compact()
    targets = AL.compute_aux_targets(compact, 0, [4])
    # At tick 5 seat 0 has lost its cell: nothing is visible next turn, so
    # every canvas cell is the fog class.
    assert (targets["aux_next_owner"][0] == 0).all()
    assert not targets["aux_next_army_delta_mask"][0].any()


def test_contract_rejections():
    compact = _compact()
    with pytest.raises(AL.AuxLabelError, match="terminal"):
        AL.compute_aux_targets(compact, 0, [len(compact["armies"]) - 1])
    with pytest.raises(AL.AuxLabelError, match="seat"):
        AL.compute_aux_targets(compact, 2, [1])
    truncated = dict(compact)
    truncated["actions"] = compact["actions"][:-1]
    with pytest.raises(AL.AuxLabelError, match="cover every recorded state"):
        AL.compute_aux_targets(truncated, 0, [1])
    oversized = dict(compact)
    oversized["mountains"] = np.zeros((22, 22), bool)
    with pytest.raises(AL.AuxLabelError, match="canvas"):
        AL.compute_aux_targets(oversized, 0, [1])
