from scripts.lg45_latency_stress import BOARD, make_frame, percentile


def test_wire_fixture_has_exact_protocol_shape_and_legal_actions():
    frame = make_frame(400)
    lines = frame.wire().splitlines()

    assert len(lines) == 1 + 3 * BOARD
    assert all(len(line.split()) == BOARD for line in lines[1:])
    assert frame.action_is_legal((1, 999, -3, 9, 8))
    assert frame.action_is_legal((0, 2, 2, 1, 0))
    assert not frame.action_is_legal((0, 2, 2, 4, 0))


def test_turn800_fixture_forces_visible_mutual_touch_geometry():
    frame = make_frame(800, tactical=True)

    assert frame.types[10][10] == frame.types[10][12] == 4
    assert frame.owners[10][9:13] == (2, 1, 1, 2)
    assert sum(value == 4 for row in frame.types for value in row) == 2
    assert percentile([4.0, 1.0, 3.0, 2.0], 0.75) == 3.0
