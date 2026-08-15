"""Mechanically checked tests for the ideal competition-sampler prior."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import itertools
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from generals.core import game as core_game
from generals.core import grid as core_grid
from generals.core.env import GeneralsEnv
from training.lg45 import corpus_format as CF
from training.lg45 import corpus_v2_bounded_oracle as B
from training.lg45 import corpus_v2_exact_subset_oracle as X
from training.lg45 import corpus_v2_generals_oracle as G
from training.lg45 import corpus_v2_public_witness as W
from training.lg45 import corpus_v2_sampler_support as S


def _generated_fixture(seed: int, height: int = 18, width: int = 18):
    """Recover only the combinatorial latent choices needed by the proof."""

    env = GeneralsEnv(mode="competition", pool_size=16)
    key = jax.random.PRNGKey(seed)
    keys = jax.random.split(key, 14)
    area = height * width
    number_castles = int(
        jax.random.randint(
            keys[0], (), env.num_castles_range[0], env.num_castles_range[1] + 1
        )
    )
    minimum_mountains = math.floor(env.mountain_density_range[0] * area)
    maximum_mountains = math.floor(env.mountain_density_range[1] * area)
    number_mountains = int(
        jax.random.randint(
            keys[1], (), minimum_mountains, maximum_mountains + 1
        )
    )
    maximum_slots = min(
        area, max(1, math.ceil(env.mountain_density_range[1] * area))
    )
    _, mountain_indices = jax.lax.top_k(
        jax.random.gumbel(keys[8], shape=(area,)), maximum_slots
    )
    mountain_indices = np.asarray(mountain_indices)
    mountain_mask = np.zeros(area, dtype=bool)
    mountain_mask[mountain_indices[:number_mountains]] = True
    mountain_mask = mountain_mask.reshape(height, width)

    castle_scores = np.where(
        mountain_mask.reshape(-1),
        np.asarray(jax.random.gumbel(keys[9], shape=(area,))),
        -np.inf,
    )
    _, castle_indices = jax.lax.top_k(
        jnp.asarray(castle_scores), min(20, area)
    )
    castle_indices = np.asarray(castle_indices)
    castle_mask = np.zeros(area, dtype=bool)
    castle_mask[castle_indices[:number_castles]] = True
    castle_mask = castle_mask.reshape(height, width)
    passable = ~mountain_mask | castle_mask
    near_castle = castle_mask.copy()
    for _ in range(6):
        near_castle = np.asarray(core_grid._dilate4(jnp.asarray(near_castle))) & passable
    logits = np.where(passable, np.where(near_castle, 20.0, 0.0), -np.inf)
    _, candidates = jax.lax.top_k(
        jnp.asarray(logits.reshape(-1))
        + jax.random.gumbel(keys[2], shape=(area,)),
        core_grid.SPAWN_CANDIDATES,
    )
    candidates = tuple(
        (int(index) // width, int(index) % width)
        for index in np.asarray(candidates)
    )
    castles = tuple(
        sorted(tuple(int(value) for value in row) for row in np.argwhere(castle_mask))
    )
    state = env._make_single_state_fixed(key, height, width)
    continuation = G.CompetitionContinuationState(state, False, -1)
    certificate = S.SamplerSupportCertificate(castles, candidates)
    return continuation, certificate


def _state_from_topology(
    config: S.SamplerConfig,
    played_mountains: np.ndarray,
    positions: tuple[tuple[int, int], tuple[int, int]],
):
    height, width = played_mountains.shape
    grid = np.full((config.pad_to, config.pad_to), -2, dtype=np.int32)
    grid[:height, :width] = np.where(played_mountains, -2, 0)
    grid[positions[0]] = 1
    grid[positions[1]] = 2
    state = core_game.create_initial_state(
        jnp.asarray(grid), grid_dims=(height, width)
    )
    return G.CompetitionContinuationState(state, False, -1)


@pytest.mark.parametrize(
    "height,width,seed",
    ((18, 18, 0), (18, 21, 1), (21, 18, 2), (21, 21, 3)),
)
def test_actual_prng_outputs_are_in_ideal_sampler_support(
    height: int, width: int, seed: int
):
    state, certificate = _generated_fixture(seed, height, width)
    attestation = S.validate_sampler_support(state, certificate)
    assert attestation["positive_measure_proof"] is True
    assert attestation["prior_id"].startswith(
        "competition-sampler-support-v1:"
    )
    assert attestation["state_payload_sha256"] == W.state_payload_sha256(state)


def test_manifest_binds_sources_rules_config_and_rejects_other_priors():
    manifest = S.sampler_prior_manifest()
    descriptor = {
        name: value
        for name, value in manifest.items()
        if name not in ("prior_id", "prior_sha256")
    }
    assert manifest["prior_sha256"] == CF.sha256_bytes(
        CF.canonical_json(descriptor)
    )
    assert manifest["prior_id"] == (
        f"{S.PRIOR_NAME}:{manifest['prior_sha256']}"
    )
    assert manifest["rejected_priors"] == list(S.REJECTED_PRIORS)
    assert manifest["prng_key_or_pool_membership_claimed"] is False
    assert manifest["config"]["castle_value_range_half_open"] == [20, 26]
    assert set(manifest["source_sha256"]) >= {
        "generals/core/env.py",
        "generals/core/game.py",
        "generals/core/grid.py",
        "generals/modifiers/build_castles.py",
    }


def test_normative_config_matches_live_competition_sampler_constants():
    env = GeneralsEnv(mode="competition", pool_size=16)
    config = S.COMPETITION_CONFIG
    assert (config.min_height, config.max_height) == (
        env.min_grid_size,
        env.max_grid_size,
    )
    assert (config.min_width, config.max_width) == (
        env.min_grid_size,
        env.max_grid_size,
    )
    assert config.pad_to == env.pad_to
    assert (
        config.mountain_density_min,
        config.mountain_density_max,
    ) == env.mountain_density_range
    assert (config.min_castles, config.max_castles) == env.num_castles_range
    assert (config.castle_value_min, config.castle_value_max) == (
        env.castle_val_range
    )
    assert config.min_generals_distance == env.min_generals_distance
    assert config.max_generals_distance == env.max_generals_distance
    assert config.spawn_candidates == core_grid.SPAWN_CANDIDATES
    assert config.spawn_room_radius == core_grid.SPAWN_ROOM_RADIUS
    assert config.spawn_room_tolerance == core_grid.SPAWN_ROOM_TOLERANCE


def test_certificate_and_state_tampering_fail_closed():
    state, certificate = _generated_fixture(7)
    truth = S._initial_truth(state, S.COMPETITION_CONFIG)
    played_mountain = tuple(
        int(value)
        for value in np.argwhere(truth["mountains"][:18, :18])[0]
    )
    castles = list(certificate.stripped_castle_cells)
    castles[0] = played_mountain
    bad_castles = S.SamplerSupportCertificate(
        tuple(sorted(castles)), certificate.ordered_spawn_candidates
    )
    with pytest.raises(S.SamplerSupportError, match="played mountain"):
        S.validate_sampler_support(state, bad_castles)

    candidates = list(certificate.ordered_spawn_candidates)
    candidates[0] = played_mountain
    bad_candidates = S.SamplerSupportCertificate(
        certificate.stripped_castle_cells, tuple(candidates)
    )
    with pytest.raises(S.SamplerSupportError, match="not passable"):
        S.validate_sampler_support(state, bad_candidates)

    with pytest.raises(S.SamplerSupportError, match="unique"):
        S.SamplerSupportCertificate(
            certificate.stripped_castle_cells,
            (certificate.ordered_spawn_candidates[0],)
            * len(certificate.ordered_spawn_candidates),
        )
    with pytest.raises(S.SamplerSupportError, match="canonical"):
        S.SamplerSupportCertificate(
            tuple(reversed(certificate.stripped_castle_cells)),
            certificate.ordered_spawn_candidates,
        )

    altered = G.CompetitionContinuationState(
        state.state._replace(armies=state.state.armies.at[tuple(state.state.general_positions[0])].set(2)),
        False,
        -1,
    )
    with pytest.raises(S.SamplerSupportError, match="canonical two-general"):
        S.validate_sampler_support(altered, certificate)

    altered_pool = G.CompetitionContinuationState(
        state.state._replace(pool_idx=jnp.int32(1)), False, -1
    )
    with pytest.raises(S.SamplerSupportError, match="terminal/time status"):
        S.validate_sampler_support(altered_pool, certificate)


def _tiny_config() -> S.SamplerConfig:
    return S.SamplerConfig(
        min_height=2,
        max_height=2,
        min_width=3,
        max_width=3,
        pad_to=3,
        mountain_density_min=1 / 6,
        mountain_density_max=1 / 6,
        min_castles=1,
        max_castles=1,
        castle_value_min=1,
        castle_value_max=2,
        min_generals_distance=1,
        max_generals_distance=None,
        spawn_candidates=2,
        spawn_room_radius=1,
        spawn_room_tolerance=5,
    )


def test_reduced_sampler_latent_space_is_exhaustively_certificate_checked():
    config = _tiny_config()
    topology = np.zeros((2, 3), dtype=bool)
    cells = tuple(np.ndindex(topology.shape))
    latent_count = 0
    output_count = 0
    for castle in cells:
        for candidates in itertools.permutations(cells, config.spawn_candidates):
            latent_count += 1
            certificate = S.SamplerSupportCertificate((castle,), candidates)
            dummy = _state_from_topology(config, topology, (candidates[0], candidates[1]))
            truth = S._initial_truth(dummy, config)
            geometry = S._support_geometry(truth, certificate, config)
            first = geometry["first"]
            for second in map(tuple, np.argwhere(geometry["second_valid"])):
                for positions in ((first, second), (second, first)):
                    state = _state_from_topology(config, topology, positions)
                    attestation = S.validate_sampler_support(
                        state, certificate, config=config
                    )
                    assert attestation["positive_measure_proof"] is True
                    output_count += 1
    assert latent_count == 180
    assert output_count > latent_count


def _two_world_group():
    game = G.ExactCompetitionContinuationGame()
    for seed in range(64):
        original, certificate = _generated_fixture(seed)
        truth = S._initial_truth(original, S.COMPETITION_CONFIG)
        geometry = S._support_geometry(truth, certificate, S.COMPETITION_CONFIG)
        second_cells = [
            tuple(int(value) for value in row)
            for row in np.argwhere(geometry["second_valid"])
        ]
        if len(second_cells) < 2:
            continue
        first = geometry["first"]
        worlds = tuple(
            _state_from_topology(
                S.COMPETITION_CONFIG,
                truth["mountains"][:18, :18],
                (first, second),
            )
            for second in second_cells[:2]
        )
        hostile_tapes = []
        for world in worlds:
            row, column = (
                int(value) for value in np.asarray(world.state.general_positions[1])
            )
            chosen = None
            for direction, (dr, dc) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
                rr, cc = row + dr, column + dc
                if (
                    0 <= rr < 18
                    and 0 <= cc < 18
                    and bool(np.asarray(world.state.passable)[rr, cc])
                ):
                    chosen = np.asarray(
                        [0, row, column, direction, 0], dtype=np.int32
                    )
                    break
            if chosen is None:
                break
            hostile_tapes.append((G.PASS_ACTION, G.PASS_ACTION, chosen))
        if len(hostile_tapes) != 2:
            continue
        own_actions = (G.PASS_ACTION,) * 3
        histories = []
        for world, tape in zip(worlds, hostile_tapes, strict=True):
            state = world
            public = []
            for own, hostile in zip(own_actions, tape, strict=True):
                public.append(game.public_observation(state, 0))
                state = game.step(state, (own, hostile))
            public.append(game.public_observation(state, 0))
            histories.append(tuple(public))
        if all(
            game.observation_key(left) == game.observation_key(right)
            for left, right in zip(histories[0], histories[1], strict=True)
        ):
            return game, certificate, worlds, tuple(hostile_tapes), own_actions, histories[0]
    raise AssertionError("failed to construct deterministic same-public-prefix group")


def _oracle(horizon: int, size: int = 21):
    policies = X.policy_family()
    return B.PublicInformationBoundedOracle(
        config=B.BoundedOracleConfig(
            horizon=horizon,
            max_transitions_per_certificate=100_000,
        ),
        game=G.ExactCompetitionContinuationGame(),
        information_sets=X.FullyObservedSingletonProvider(
            np.zeros((1, size, size), dtype=bool), horizon=horizon
        ),
        defender_policies=policies,
        hostile_policies=policies,
    )


def _move_action(source: tuple[int, int], destination: tuple[int, int]):
    offsets = ((-1, 0), (1, 0), (0, -1), (0, 1))
    delta = destination[0] - source[0], destination[1] - source[1]
    return np.asarray(
        [0, source[0], source[1], offsets.index(delta), 0], dtype=np.int32
    )


def _shortest_path(
    passable: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
    *,
    blocked: frozenset[tuple[int, int]] = frozenset(),
):
    queue = deque([start])
    previous = {start: None}
    while queue:
        current = queue.popleft()
        if current == goal:
            path = []
            while current is not None:
                path.append(current)
                current = previous[current]
            return tuple(reversed(path))
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            candidate = current[0] + dr, current[1] + dc
            if (
                0 <= candidate[0] < passable.shape[0]
                and 0 <= candidate[1] < passable.shape[1]
                and passable[candidate]
                and candidate not in blocked
                and candidate not in previous
            ):
                previous[candidate] = current
                queue.append(candidate)
    return None


def _drain_path(
    passable: np.ndarray,
    general: tuple[int, int],
    hostile_target: tuple[int, int],
):
    def visit(path):
        if len(path) == 6:
            return tuple(path)
        current = path[-1]
        neighbors = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            candidate = current[0] + dr, current[1] + dc
            if (
                0 <= candidate[0] < passable.shape[0]
                and 0 <= candidate[1] < passable.shape[1]
                and passable[candidate]
                and candidate != hostile_target
                and candidate not in path
            ):
                neighbors.append(candidate)
        neighbors.sort(
            key=lambda cell: (
                -abs(cell[0] - hostile_target[0])
                - abs(cell[1] - hostile_target[1]),
                cell,
            )
        )
        for candidate in neighbors:
            result = visit([*path, candidate])
            if result is not None:
                return result
        return None

    return visit([general])


def _diamond_routes(
    passable: np.ndarray,
    hostile_general: tuple[int, int],
    target: tuple[int, int],
    defender_land: tuple[tuple[int, int], ...],
):
    blocked = frozenset(defender_land) - {target}
    choices = []
    for row, column in np.ndindex(passable.shape):
        start = row, column
        if not passable[start] or start in blocked:
            continue
        for dr, dc in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            convergence = row + dr, column + dc
            first_mid = row + dr, column
            second_mid = row, column + dc
            cells = (convergence, first_mid, second_mid)
            if any(
                not (
                    0 <= cell[0] < passable.shape[0]
                    and 0 <= cell[1] < passable.shape[1]
                )
                or not passable[cell]
                or cell in blocked
                for cell in cells
            ):
                continue
            if any(
                max(abs(mid[0] - own[0]), abs(mid[1] - own[1])) <= 1
                for mid in (first_mid, second_mid)
                for own in defender_land
            ):
                continue
            prefix = _shortest_path(
                passable,
                hostile_general,
                start,
                blocked=blocked | frozenset(cells),
            )
            suffix = _shortest_path(
                passable,
                convergence,
                target,
                blocked=blocked | {start, first_mid, second_mid},
            )
            if prefix is None or suffix is None:
                continue
            left = (*prefix, first_mid, *suffix)
            right = (*prefix, second_mid, *suffix)
            if len(set(left)) != len(left) or len(set(right)) != len(right):
                continue
            choices.append((len(left), left, right))
    if not choices:
        return None
    _, left, right = min(
        choices, key=lambda value: (value[0], value[1], value[2])
    )
    return left, right


def _conveyor_action(observation, path: tuple[tuple[int, int], ...]):
    armies = np.asarray(observation[0])
    owned = np.asarray(observation[5], dtype=bool)
    if owned[path[0]] and int(armies[path[0]]) >= 2:
        return _move_action(path[0], path[1])
    for index in range(len(path) - 2, 0, -1):
        if owned[path[index]] and int(armies[path[index]]) >= 2:
            return _move_action(path[index], path[index + 1])
    return G.PASS_ACTION.copy()


@dataclass(frozen=True)
class _FixedVisibleMovePolicy:
    source: tuple[int, int]
    destination: tuple[int, int]
    policy_id: str
    policy_manifest: dict

    @classmethod
    def create(cls, source: tuple[int, int], destination: tuple[int, int]):
        descriptor = {
            "action_source": "latest exact public observation only",
            "destination": list(destination),
            "format": "lg45-test-fixed-visible-move-policy",
            "no_hidden_state": True,
            "source": list(source),
            "source_sha256": CF.file_sha256(Path(__file__).resolve()),
            "version": 1,
        }
        digest = CF.sha256_bytes(CF.canonical_json(descriptor))
        return cls(
            source,
            destination,
            f"lg45-test-fixed-visible-move-v1:{digest}",
            {**descriptor, "manifest_sha256": digest},
        )

    def action(self, public_history, seat: int):
        assert seat in (0, 1) and public_history
        observation = public_history[-1]
        armies = np.asarray(observation[0])
        owned = np.asarray(observation[5], dtype=bool)
        known_passable = (
            np.asarray(observation[4], dtype=bool)
            | owned
            | np.asarray(observation[6], dtype=bool)
        )
        if (
            owned[self.source]
            and int(armies[self.source]) >= 2
            and known_passable[self.destination]
        ):
            return _move_action(self.source, self.destination)
        return G.PASS_ACTION.copy()


def _prospective_negative_group():
    game = G.ExactCompetitionContinuationGame()
    policies = X.policy_family()
    for seed in range(32):
        initial, certificate = _generated_fixture(seed)
        truth = S._initial_truth(initial, S.COMPETITION_CONFIG)
        passable = ~np.asarray(truth["mountains"][:18, :18], dtype=bool)
        defender_general, hostile_general = (
            tuple(int(value) for value in row) for row in truth["positions"]
        )
        targets = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            target = defender_general[0] + dr, defender_general[1] + dc
            if (
                0 <= target[0] < 18
                and 0 <= target[1] < 18
                and passable[target]
            ):
                targets.append(target)
        for target in targets:
            drain = _drain_path(passable, defender_general, target)
            if drain is None:
                continue
            routes = _diamond_routes(
                passable, hostile_general, target, drain
            )
            if routes is None:
                continue
            states = [initial, initial]
            histories = [[[], []], [[], []]]
            own_actions = []
            hostile_tapes = [[], []]

            def advance(own_action, hostile_actions):
                own_actions.append(np.asarray(own_action, dtype=np.int32))
                for index in range(2):
                    observations = [
                        game.public_observation(states[index], seat)
                        for seat in (0, 1)
                    ]
                    for seat in (0, 1):
                        histories[index][seat].append(observations[seat])
                    hostile_action = np.asarray(
                        hostile_actions[index], dtype=np.int32
                    )
                    assert game.is_legal(states[index], 0, own_action)
                    assert game.is_legal(states[index], 1, hostile_action)
                    hostile_tapes[index].append(hostile_action)
                    states[index] = game.step(
                        states[index], (own_action, hostile_action)
                    )
                assert game.observation_key(
                    histories[0][0][-1]
                ) == game.observation_key(histories[1][0][-1])

            wait_steps = max(100, 2 * len(routes[0]) + 24)
            for _ in range(wait_steps):
                own = _conveyor_action(
                    game.public_observation(states[0], 0), drain
                )
                advance(own, (G.PASS_ACTION, G.PASS_ACTION))
            for ordinal in range(1, len(routes[0])):
                own = _conveyor_action(
                    game.public_observation(states[0], 0), drain
                )
                advance(
                    own,
                    (
                        _move_action(
                            routes[0][ordinal - 1], routes[0][ordinal]
                        ),
                        _move_action(
                            routes[1][ordinal - 1], routes[1][ordinal]
                        ),
                    ),
                )

            attack = _FixedVisibleMovePolicy.create(target, defender_general)
            for _ in range(8):
                current = [
                    game.public_observation(states[index], 0)
                    for index in range(2)
                ]
                if game.observation_key(current[0]) != game.observation_key(
                    current[1]
                ):
                    break
                losses = []
                for defender in policies:
                    for index in range(2):
                        defender_history = (*histories[index][0], current[index])
                        hostile_observation = game.public_observation(
                            states[index], 1
                        )
                        hostile_history = (
                            *histories[index][1],
                            hostile_observation,
                        )
                        defender_action = defender.action(defender_history, 0)
                        hostile_action = attack.action(hostile_history, 1)
                        successor = game.step(
                            states[index], (defender_action, hostile_action)
                        )
                        losses.append(game.winner(successor) == 1)
                if all(losses):
                    public_history = tuple((*histories[0][0], current[0]))
                    return (
                        game,
                        initial,
                        certificate,
                        tuple(states),
                        tuple(tuple(value) for value in hostile_tapes),
                        tuple(own_actions),
                        public_history,
                        attack,
                    )
                own = _conveyor_action(current[0], drain)
                advance(own, (G.PASS_ACTION, G.PASS_ACTION))
    raise AssertionError("failed to construct prospective negative witness group")


def test_two_world_public_digest_only_replay_binding_and_h1_4_measurement():
    game, certificate, worlds, hostile_tapes, own_actions, history = (
        _two_world_group()
    )
    support = S.CertifiedSamplerSupport(
        tuple((world, certificate) for world in worlds)
    )
    candidates = tuple(
        W.HiddenTraceCandidate(world, tape)
        for world, tape in zip(worlds, hostile_tapes, strict=True)
    )
    verified = S.build_sampler_witness_catalog(
        candidates,
        defender_seat=0,
        defender_public_history=history,
        defender_actions=own_actions,
        certified_support=support,
        game=game,
    )
    assert len(verified.catalog.records) == 2
    assert support.support_id.startswith("competition-sampler-support-v1:")
    results = [
        _oracle(horizon).search_information_set(
            verified.catalog.information_set(), defender_seat=0
        )
        for horizon in range(1, 5)
    ]
    assert all(result.valid for result in results)
    # This early, distant two-world group checks the proof plumbing but is not a
    # negative threat witness: every manifest defender family survives H1--4.
    assert [result.recoverable for result in results] == [True] * 4


def test_prospective_two_world_group_proves_u0_for_manifest_family_h1_4():
    (
        game,
        initial,
        certificate,
        current_states,
        hostile_tapes,
        own_actions,
        history,
        hostile_policy,
    ) = _prospective_negative_group()
    support = S.CertifiedSamplerSupport(((initial, certificate),))
    verified = S.build_sampler_witness_catalog(
        tuple(
            W.HiddenTraceCandidate(initial, tape) for tape in hostile_tapes
        ),
        defender_seat=0,
        defender_public_history=history,
        defender_actions=own_actions,
        certified_support=support,
        game=game,
    )
    assert len(verified.catalog.records) == 2
    assert len({W.state_payload_sha256(state) for state in current_states}) == 2
    assert (
        game.observation_key(game.public_observation(current_states[0], 0))
        == game.observation_key(game.public_observation(current_states[1], 0))
    )
    assert hostile_policy.policy_manifest["no_hidden_state"] is True
    assert hostile_policy.policy_id.endswith(
        hostile_policy.policy_manifest["manifest_sha256"]
    )

    results = []
    for horizon in range(1, 5):
        oracle = B.PublicInformationBoundedOracle(
            config=B.BoundedOracleConfig(
                horizon=horizon,
                max_transitions_per_certificate=100_000,
            ),
            game=game,
            information_sets=X.FullyObservedSingletonProvider(
                np.zeros((1, 21, 21), dtype=bool), horizon=horizon
            ),
            defender_policies=X.policy_family(),
            hostile_policies=(hostile_policy,),
        )
        results.append(
            oracle.search_information_set(
                verified.catalog.information_set(), defender_seat=0
            )
        )
    assert all(result.valid for result in results)
    assert [result.recoverable for result in results] == [False] * 4
    assert [result.defender_policy_id for result in results] == [None] * 4


def test_support_adapter_rejects_unattested_state_not_boolean_claim():
    state, certificate = _generated_fixture(11)
    support = S.CertifiedSamplerSupport(((state, certificate),))
    other, _ = _generated_fixture(12)
    with pytest.raises(W.PublicWitnessError, match="lacks.*certificate"):
        support.certify(other)
    attestation = support.certify(state)
    assert attestation["attestation_sha256"] == CF.sha256_bytes(
        CF.canonical_json(
            {
                name: value
                for name, value in attestation.items()
                if name != "attestation_sha256"
            }
        )
    )
