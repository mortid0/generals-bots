"""Focused contracts for compact Stage 12 action-trace evidence."""

from __future__ import annotations

import dataclasses

import pytest

from competition import action_trace as A


def _entry(runner: str, seat: int, digests: tuple[str, ...]) -> A.ActionTraceEntry:
    return A.ActionTraceEntry(
        "candidate",
        runner,
        "0000000001:18x18",
        "latest",
        seat,
        digests,
    )


def test_trace_root_is_domain_separated_ordered_and_length_sensitive():
    first = A.joint_action_sha256(((1, 9, 8, 7, 6), (0, 1, 2, 3, 0)))
    turns = (first, "a" * 64)

    assert first == "393b3c8b8c309b6a2e8b9c468d80a29e4fae40d061a31583fc0def6100f53d60"
    assert A.action_trace_sha256(turns) == (
        "60d90d61e241c3036ba040493fa7e17aca7580347cefc5721518a1d85a57d743"
    )
    assert A.action_trace_sha256(turns) != A.action_trace_sha256(turns[:1])
    assert A.action_trace_sha256(turns) != A.action_trace_sha256(tuple(reversed(turns)))


def test_streaming_sidecar_round_trip_filters_after_full_verification(tmp_path):
    path = tmp_path / "traces.jsonl"
    first = _entry("jax", 0, ("a" * 64, "b" * 64))
    second = _entry("jax", 1, ("c" * 64,))
    with A.ActionTraceSidecarWriter(path) as writer:
        writer.write(first)
        writer.write(second)
        assert all("action_digests" not in row for row in writer._index_rows)
    descriptor = writer.descriptor

    assert descriptor["record_count"] == 2
    assert descriptor["nbytes"] == path.stat().st_size
    assert A.read_action_trace_sidecar(
        descriptor,
        case_keys=(second.case_key,),
        runner="jax",
        candidate_id="candidate",
    ) == (second,)
    visited = []
    assert A.scan_action_trace_sidecar(
        descriptor,
        visited.append,
        case_keys=(first.case_key,),
        runner="jax",
        candidate_id="candidate",
    ) == 1
    assert visited == [first]

    with pytest.raises(FileExistsError, match="choose a fresh path"):
        A.ActionTraceSidecarWriter(path)
    assert path.stat().st_size == descriptor["nbytes"]

    with pytest.raises(ValueError, match="duplicate action-trace entry"):
        with A.ActionTraceSidecarWriter(tmp_path / "duplicate.jsonl") as duplicate:
            duplicate.write(first)
            duplicate.write(first)

    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="entry JSON|byte count"):
        A.read_action_trace_sidecar(descriptor)


def test_localization_reports_first_action_or_length_divergence():
    jax = _entry("jax", 0, ("a" * 64, "b" * 64, "c" * 64))
    cpp = _entry("cpp", 0, ("a" * 64, "f" * 64, "c" * 64))
    mismatch = A.localize_action_trace_mismatches((jax,), (cpp,))[0]
    assert mismatch["reason"] == "action_mismatch"
    assert mismatch["first_divergent_turn"] == 1
    assert mismatch["jax_action_sha256"] == "b" * 64
    assert mismatch["cpp_action_sha256"] == "f" * 64

    shorter = dataclasses.replace(cpp, action_digests=("a" * 64, "b" * 64))
    length = A.localize_action_trace_mismatches((jax,), (shorter,))[0]
    assert length["reason"] == "action_trace_length_mismatch"
    assert length["first_divergent_turn"] == 2
    assert length["jax_action_sha256"] == "c" * 64
    assert length["cpp_action_sha256"] is None
