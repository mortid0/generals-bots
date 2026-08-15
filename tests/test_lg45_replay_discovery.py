from __future__ import annotations

import gzip
import json
from pathlib import Path
from unittest import mock

from training.lg45 import replay_discovery as D


def _replay(*, build: bool = False) -> dict:
    height, width = 18, 18
    generals = [[1, 1], [16, 16]]
    armies = []
    owners = []
    for tick in range(3):
        army = [[0 for _ in range(width)] for _ in range(height)]
        owner = [[-1 for _ in range(width)] for _ in range(height)]
        for seat, (row, col) in enumerate(generals):
            owner[row][col] = seat
            army[row][col] = 1 + int(tick >= 2)
        if build:
            owner[1][10] = 0
            army[1][10] = (35, 0, 1)[tick]
        armies.append(army)
        owners.append(owner)
    ticks = [
        {"armies": army, "owners": owner}
        for army, owner in zip(armies, owners, strict=True)
    ]
    if build:
        ticks[1]["built"] = [[1, 10]]

    return {
        "castles": [],
        "dims": {"cols": width, "rows": height},
        "generals": generals,
        "mountains": [[0, 0], [17, 17]],
        "players": ["alpha", "beta"],
        "seed": 7,
        "ticks": ticks,
        "total_ticks": 2,
        "version": 1,
        "winner": -1,
    }


def _rotate_board(value: dict) -> dict:
    height, width = value["dims"]["rows"], value["dims"]["cols"]

    def rotate(items):
        return [[col, height - 1 - row] for row, col in items]

    result = dict(value)
    result["dims"] = {"rows": width, "cols": height}
    result["generals"] = list(reversed(rotate(value["generals"])))
    result["mountains"] = rotate(value["mountains"])
    result["castles"] = rotate(value["castles"])
    return result


def test_worker_budget_reserves_gpu_feeding_headroom():
    assert D.recommended_workers(hardware_threads=32) == 24
    assert D.recommended_workers(hardware_threads=8) == 1


def test_discovery_pool_uses_explicit_spawn_context(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "game.json").write_bytes(D.canonical_json(_replay()))

    class InlinePool:
        def __init__(self, *, max_workers, mp_context):
            assert max_workers == 1
            assert mp_context.get_start_method() == "spawn"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def map(self, function, tasks, chunksize):
            return map(function, tasks)


    with mock.patch.object(D.concurrent.futures, "ProcessPoolExecutor", InlinePool):
        D.discover([D.Source("sample", source)], workers=1)

def test_board_hash_is_d4_and_seat_invariant():
    replay = _replay()
    assert D.canonical_board_sha256(replay) == D.canonical_board_sha256(
        _rotate_board(replay)
    )


def test_reconstructor_detects_build_and_scheduled_growth():
    parsed = D.validate_replay(_replay(build=True))
    reconstructed = D.reconstruct_actions(parsed)
    assert reconstructed.unexplained_ticks == 0
    assert reconstructed.builds == ((0, 0, 1, 10, 35),)


def test_reconstructor_counts_distinct_actor_action_ambiguity():
    replay = _replay()
    replay["ticks"] = replay["ticks"][:2]
    replay["total_ticks"] = 1
    for tick in replay["ticks"]:
        tick["owners"][1][2] = 0
        tick["owners"][1][3] = 0
    replay["ticks"][0]["armies"][1][2] = 2
    replay["ticks"][0]["armies"][1][3] = 1
    replay["ticks"][1]["armies"][1][2] = 1
    replay["ticks"][1]["armies"][1][3] = 2

    reconstructed = D.reconstruct_actions(D.validate_replay(replay))

    assert reconstructed.unexplained_ticks == 0
    assert reconstructed.ambiguous_ticks == 1
    assert reconstructed.ambiguous_actor_actions == 1
    assert reconstructed.max_action_pair_solutions == 2


def test_reconstructor_rejects_manifested_build_transition_disagreement():
    replay = _replay(build=True)
    replay["ticks"] = replay["ticks"][:2]
    replay["total_ticks"] = 1
    replay["ticks"][1]["armies"][1][10] = 35

    reconstructed = D.reconstruct_actions(D.validate_replay(replay))

    assert reconstructed.unexplained_ticks == 1
    assert reconstructed.build_disagreement_ticks == 1
    assert reconstructed.builds == ()


def test_discovery_deduplicates_gzip_and_reference_payloads(tmp_path: Path):
    payload = D.canonical_json(_replay())
    live = tmp_path / "live"
    sprint = tmp_path / "sprint"
    retained = tmp_path / "retained"
    live.mkdir()
    sprint.mkdir()
    retained.mkdir()
    (live / "one.json").write_bytes(payload)
    (sprint / "two.json.gz").write_bytes(gzip.compress(payload, mtime=123))
    (retained / "old.json").write_bytes(payload)

    index, performance = D.discover(
        [D.Source("live", live), D.Source("sprint", sprint)],
        reference_directory=retained,
        workers=1,
    )
    assert index["counts"] == {
        "all_action_tuples_unique_files": 2,
        "ambiguous_actor_actions": 0,
        "ambiguous_files": 0,
        "ambiguous_ticks": 0,
        "board_overlap_with_reference": 1,
        "build_disagreement_files": 0,
        "build_disagreement_ticks": 0,
        "build_events": 0,
        "cross_source_duplicate_payloads": 1,
        "duplicate_files": 1,
        "duplicate_payload_groups": 1,
        "exact_payload_overlap_with_reference": 1,
        "exact_rule_compatible_files": 2,
        "input_files": 2,
        "invalid_files": 0,
        "labelled_actor_turns": 8,
        "manifested_build_events": 0,
        "unique_actor_turns": 8,
        "unique_boards": 1,
        "unique_payloads": 1,
        "valid_files": 2,
    }
    assert len(index["records"]) == 1
    assert len(index["records"][0]["aliases"]) == 2
    assert index["records"][0]["reference_exact_matches"] == ["old.json"]
    assert performance.files == 3
    assert D.summary(index)["index_sha256"] == index["index_sha256"]


def test_index_is_deterministic_across_runs(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "game.json").write_text(json.dumps(_replay()))
    first, _ = D.discover([D.Source("sample", source)], workers=1)
    second, _ = D.discover([D.Source("sample", source)], workers=1)
    assert first == second
    assert first["index_sha256"] == second["index_sha256"]


def test_quarantine_preserves_one_payload_for_duplicate_aliases(tmp_path: Path):
    payload = D.canonical_json(_replay(build=True))
    live = tmp_path / "live"
    sprint = tmp_path / "sprint"
    live.mkdir()
    sprint.mkdir()
    (live / "one.json").write_bytes(payload)
    (sprint / "two.json.gz").write_bytes(gzip.compress(payload, mtime=123))
    sources = [D.Source("live", live), D.Source("sprint", sprint)]
    index, _ = D.discover(sources, workers=1)
    root = tmp_path / "quarantine"

    verification = D.preserve_quarantine(index, sources, root)

    assert verification["unique_payloads"] == 1
    assert verification["source_aliases"] == 2
    assert len(list((root / "payloads").rglob("*.json"))) == 1
    manifest = json.loads((root / "MANIFEST.json").read_bytes())
    assert manifest["admission_status"] == D.QUARANTINE_STATUS
    assert manifest["origin_authenticated"] is False
    assert manifest["rights_authenticated"] is False
    assert manifest["training_use_authorized"] is False
    attestations = json.loads((root / "action_attestations.json").read_bytes())
    assert attestations["entries"][0]["build_events"] == [
        {"col": 10, "cost": 35, "general_manhattan": 9, "row": 1, "seat": 0, "tick": 0}
    ]
    assert D.verify_quarantine(root) == verification
    try:
        D.preserve_quarantine(index, sources, root)
    except FileExistsError:
        pass
    else:
        raise AssertionError("quarantine preservation replaced an existing root")


def test_discovery_rejects_more_than_worker_cap(tmp_path: Path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "game.json").write_bytes(D.canonical_json(_replay()))
    try:
        D.discover([D.Source("sample", source)], workers=25)
    except ValueError as error:
        assert "1..24" in str(error)
    else:
        raise AssertionError("worker cap was not enforced")
