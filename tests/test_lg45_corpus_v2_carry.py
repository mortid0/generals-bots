"""Focused persistence tests for the production-v2 public carry journal."""

from __future__ import annotations

import numpy as np
import pytest

from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_carry as C
from training.lg45 import corpus_v2_labels as L


def _contract() -> dict[str, object]:
    return C.build_contract(
        lanes=2,
        height=21,
        width=21,
        publisher_contract_sha256="1" * 64,
        spool_contract_sha256="2" * 64,
    )


def _carry(value: int) -> L.PublicTagCarry:
    carry = L.PublicTagCarry.empty(2, 21, 21)
    carry.initialized[:] = True
    carry.episode_sequence[:] = value
    carry.contact_seen[:, 0] = bool(value % 2)
    return carry


def test_carry_journal_round_trip_pair_binding_and_two_state_rotation(tmp_path):
    root = tmp_path / "carry"
    contract = _contract()
    with C.PublicCarryJournal(root, contract, resume=False) as journal:
        assert journal.latest() is None
        for sequence in range(3):
            journal.append(
                sequence,
                pair_sha256=f"{sequence + 3:x}" * 64,
                carry=_carry(sequence + 1),
            )
        assert journal.next_sequence == 3
        assert np.all(journal.latest().episode_sequence == 3)
        assert sorted(path.name for path in (root / C.STATE_DIRECTORY).iterdir()) == [
            C.state_name(2),
            C.state_name(3),
        ]

    with C.PublicCarryJournal(root, contract, resume=True) as resumed:
        assert resumed.next_sequence == 3
        assert np.all(resumed.latest().episode_sequence == 3)
        with pytest.raises(C.CarryJournalError, match="another pair"):
            resumed.append(1, pair_sha256="f" * 64, carry=_carry(2))


def test_carry_journal_recovers_state_write_before_progress(tmp_path, monkeypatch):
    root = tmp_path / "carry"
    contract = _contract()
    original = CF.write_json_atomic
    with C.PublicCarryJournal(root, contract, resume=False) as journal:
        def fail_progress(path, value, **kwargs):
            if str(path).endswith(C.PROGRESS_FILE):
                raise RuntimeError("injected after carry write")
            return original(path, value, **kwargs)

        monkeypatch.setattr(CF, "write_json_atomic", fail_progress)
        with pytest.raises(RuntimeError, match="after carry write"):
            journal.append(0, pair_sha256="3" * 64, carry=_carry(1))
    monkeypatch.setattr(CF, "write_json_atomic", original)

    with C.PublicCarryJournal(root, contract, resume=True) as resumed:
        assert resumed.next_sequence == 1
        assert resumed.progress["records"][0]["pair_sha256"] == "3" * 64
        assert np.all(resumed.latest().episode_sequence == 1)


def test_carry_journal_authenticates_latest_bytes_and_inventory(tmp_path):
    root = tmp_path / "carry"
    contract = _contract()
    with C.PublicCarryJournal(root, contract, resume=False) as journal:
        journal.append(0, pair_sha256="3" * 64, carry=_carry(1))

    (root / C.STATE_DIRECTORY / "unexpected").write_bytes(b"x")
    with pytest.raises(C.CarryJournalError, match="inventory"):
        C.PublicCarryJournal(root, contract, resume=True).__enter__()

