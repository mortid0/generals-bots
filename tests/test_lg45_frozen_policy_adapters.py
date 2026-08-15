"""Fail-closed parity/smoke tests for retained frozen opponent adapters."""

from __future__ import annotations

import os
import shlex
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from competition import protocol
from competition.fixed_boards import generate_fixed_board
from competition.submission_fidelity import HarnessConfig, SubmissionHarness
from competition.subprocess_evaluation import (
    ProcessAgent,
    action_is_legal,
    play_paired_subprocess_games,
    transition,
)
from generals.core import game
from training import policy as P
from training import wire as W
from training.lg45 import evaluation as E
from training.lg45 import frozen_policy_adapters as A


REPOSITORY = Path(__file__).resolve().parents[1]
RUN_INTEGRATION = os.environ.get("LG45_FROZEN_POLICY_INTEGRATION") == "1"
INTEGRATION = pytest.mark.skipif(
    not RUN_INTEGRATION,
    reason="set LG45_FROZEN_POLICY_INTEGRATION=1 for clean builds/checkpoint parity",
)


def _initial_state():
    return generate_fixed_board(17, (18, 19))


def _public_frame(state, seat: int) -> W.WireFrame:
    return W.encode_wire(game.get_observation(state, seat))


def _pass_agent(root: Path) -> ProcessAgent:
    root.mkdir()
    source = root / "pass.py"
    source.write_text(
        """import sys

handshake = sys.stdin.readline()
if handshake:
    _, height, _ = map(int, handshake.split())
    while True:
        if not sys.stdin.readline():
            break
        for _ in range(3 * height):
            if not sys.stdin.readline():
                raise SystemExit(2)
        print("1 0 0 0 0", flush=True)
""",
        encoding="utf-8",
    )
    run_sh = root / "run.sh"
    run_sh.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        f"exec {shlex.quote(sys.executable)} -u pass.py\n",
        encoding="utf-8",
    )
    run_sh.chmod(0o700)
    return ProcessAgent("canonical-pass", run_sh)


def test_all_four_artifacts_and_bound_runtime_sources_authenticate():
    audits = {
        policy_id: A.authenticate_policy(REPOSITORY, policy_id)
        for policy_id in A.POLICIES
    }

    assert set(audits) == {"run3", "a9", "run42", "lg45-parent"}
    assert all(item["public_input_only"] for item in audits.values())
    assert all(not item["production_ready"] for item in audits.values())
    assert all(not item["production_wired"] for item in audits.values())
    assert audits["run3"]["archive"]["member_count"] == 10
    assert audits["a9"]["archive"]["member_count"] == 10
    assert audits["run42"]["runtime_sources"]["file_count"] == 17
    assert (
        audits["lg45-parent"]["checkpoint_contract"]["contract_sha256"]
        == A.LG45_PARENT_CONTRACT_SHA256
    )
    assert audits["lg45-parent"]["checkpoint_contract"]["source_file_count"] == 21


def test_public_frame_encoder_matches_protocol_and_rejects_privileged_state():
    state = _initial_state()
    observation = game.get_observation(state, 0)
    frame = W.encode_wire(observation)

    assert A.encode_public_frame(frame, (18, 19)) == protocol.encode_observation(
        observation, (18, 19)
    )
    with pytest.raises(TypeError, match="only WireFrame"):
        A.normalize_public_frame(state, (18, 19))
    with pytest.raises(ValueError, match="18..21"):
        A.normalize_public_frame(frame, (17, 19))

    hidden = (np.asarray(frame.type_grid) == W.TYPE_FOG) | (
        np.asarray(frame.type_grid) == W.TYPE_STRUCTURE_IN_FOG
    )
    row, column = np.argwhere(hidden)[0]
    leaked = frame._replace(army_grid=frame.army_grid.at[row, column].set(9))
    with pytest.raises(A.FrozenPolicyAdapterError, match="hidden army/owner"):
        A.normalize_public_frame(leaked, (18, 19))


@pytest.fixture(scope="module", params=("run3", "a9", "run42"))
def prepared_native(request, tmp_path_factory):
    destination = tmp_path_factory.mktemp(f"{request.param}-build") / "prepared"
    return A.prepare_native_policy(REPOSITORY, request.param, destination)


@INTEGRATION
def test_native_adapter_one_step_matches_raw_runner_and_resets(prepared_native):
    state = _initial_state()
    frame = _public_frame(state, 0)
    config = HarnessConfig(
        first_deadline_s=30.0,
        later_deadline_s=2.0,
        extra_reply_grace_s=0.0,
    )

    with prepared_native.open_session(
        seat=0, grid_dims=(18, 19), config=config
    ) as session:
        adapted = session.act(frame)
        with pytest.raises(TypeError, match="only WireFrame"):
            session.act(state)

    with SubmissionHarness(
        prepared_native.run_sh,
        player_id=0,
        height=18,
        width=19,
        config=config,
        env=prepared_native.environment,
        unset_env=prepared_native.unset_environment,
    ) as raw:
        direct = raw.request(protocol.encode_observation(game.get_observation(state, 0), (18, 19)))

    with prepared_native.open_session(
        seat=0, grid_dims=(18, 19), config=config
    ) as reset:
        repeated = reset.act(frame)

    assert direct.fault is None and not direct.forfeited
    assert adapted == direct.action == repeated
    assert action_is_legal(state, 0, adapted)
    assert prepared_native.manifest["rehearsal_only"] is True
    assert prepared_native.manifest["production_ready"] is False


@INTEGRATION
def test_native_adapter_tiny_exact_game_is_legal_and_seat_swapped(
    prepared_native, tmp_path
):
    results = play_paired_subprocess_games(
        _initial_state(),
        prepared_native.process_agent(),
        _pass_agent(tmp_path / "pass-agent"),
        max_turn=2,
        config=HarnessConfig(
            first_deadline_s=30.0,
            later_deadline_s=2.0,
            extra_reply_grace_s=0.0,
        ),
    )

    assert tuple(item.candidate_seat for item in results) == (0, 1)
    assert all(item.turns == 2 for item in results)
    assert all(item.passed for item in results)
    assert all(item.illegal_actions == (0, 0) for item in results)
    assert all(item.clean_eof == (True, True) for item in results)


@INTEGRATION
def test_lg45_parent_cpu_one_step_evaluator_parity_and_tiny_public_game():
    adapter = A.load_lg45_parent_cpu(REPOSITORY)
    initial = _initial_state()
    first_frame = _public_frame(initial, 0)
    session = adapter.open_cpu_session(seat=0, grid_dims=(18, 19))
    first = session.decide(first_frame)

    direct_forward = jax.jit(
        lambda inputs: E.checkpoint_actor_forward(
            adapter.params,
            inputs,
            adapter.config,
            active_depth=3,
            compute_dtype=jnp.bfloat16,
        )
    )
    direct_outputs = direct_forward(first.inputs)
    for adapted, direct in zip(first.outputs, direct_outputs, strict=True):
        np.testing.assert_array_equal(np.asarray(adapted), np.asarray(direct))
    direct_dist = P.make_dist(
        direct_outputs, first.inputs.move_mask8, first.inputs.build_mask
    )
    direct_action = tuple(int(value) for value in np.asarray(P.greedy(direct_dist)))
    assert first.action == direct_action
    assert action_is_legal(initial, 0, first.action)

    next_state, _ = transition(initial, (first.action, (1, 0, 0, 0, 0)))
    second = session.decide(_public_frame(next_state, 0))
    assert action_is_legal(next_state, 0, second.action)

    seat_swapped = adapter.open_cpu_session(
        seat=1, grid_dims=(18, 19)
    ).decide(_public_frame(initial, 1))
    reset = adapter.open_cpu_session(
        seat=0, grid_dims=(18, 19)
    ).decide(first_frame)
    assert action_is_legal(initial, 1, seat_swapped.action)
    assert reset.action == first.action
    assert adapter.manifest["production_ready"] is False
    assert adapter.manifest["rtx_benchmark"] == (
        "deferred-until-evaluator-source-freeze"
    )
