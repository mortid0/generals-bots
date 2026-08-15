from __future__ import annotations

import copy
import math

import jax
import pytest

from training.run4 import (
    CurriculumStage,
    Run4Config,
    Run4ModelConfig,
    campaign_config,
    pilot_config,
    run41_campaign_config,
    scale_model_config,
)
from training.run4 import network as N


def _sample_counts(config: Run4Config) -> tuple[int, int, int]:
    total = 2 * config.num_envs * config.rollout_length
    selected = int(total * config.advantage_top_fraction)
    return total, selected, selected // config.minibatch_size


def test_strict_json_round_trip_and_file_round_trip(tmp_path):
    original = pilot_config()
    payload = original.to_dict()
    assert Run4Config.from_dict(payload) == original

    path = tmp_path / "run4.json"
    original.save(path)
    assert Run4Config.load(path) == original


@pytest.mark.parametrize(
    "mutation, match",
    [
        (lambda value: value.update(extra=True), "fields mismatch"),
        (lambda value: value["model"].update(extra=True), "unexpected"),
        (lambda value: value.update(format="wrong"), "format mismatch"),
        (lambda value: value.update(version=999), "version mismatch"),
    ],
)
def test_json_rejects_unknown_fields_and_wrong_envelope(mutation, match):
    payload = copy.deepcopy(pilot_config().to_dict())
    mutation(payload)
    with pytest.raises((TypeError, ValueError), match=match):
        Run4Config.from_dict(payload)


@pytest.mark.parametrize("fraction", ["bad", None, math.nan, math.inf])
def test_advantage_fraction_is_validated_before_sample_arithmetic(fraction):
    with pytest.raises(ValueError, match="advantage_top_fraction must be a finite"):
        Run4Config(advantage_top_fraction=fraction)


def test_config_invariants_fail_closed():
    with pytest.raises(ValueError, match="divisible"):
        Run4ModelConfig(embed_dim=250, num_heads=8)
    with pytest.raises(ValueError, match="exact competition"):
        Run4Config(curriculum=(CurriculumStage(2, 6),))
    with pytest.raises(ValueError, match="at least one minibatch"):
        Run4Config(
            num_envs=1,
            rollout_length=16,
            segment_length=16,
            minibatch_size=32,
            pool_size=16,
            advantage_top_fraction=0.25,
        )


def test_named_training_profiles_have_exact_resource_counts():
    pilot = pilot_config()
    assert pilot.num_envs == 32
    assert pilot.rollout_length == 128
    assert pilot.segment_length == 16
    assert pilot.minibatch_size == 512
    assert pilot.pool_size == 1024
    assert pilot.eval_games == 128
    assert (
        pilot.model.embed_dim,
        pilot.model.depth,
        pilot.model.num_heads,
        pilot.model.temporal_hidden,
    ) == (192, 4, 6, 256)
    assert _sample_counts(pilot) == (8192, 2048, 4)

    campaign = campaign_config()
    assert campaign == Run4Config()
    assert _sample_counts(campaign) == (131072, 32768, 32)

    run41 = run41_campaign_config()
    assert run41.num_envs == 64
    assert run41.rollout_length == 512
    assert run41.segment_length == 16
    assert run41.pool_size == 4096
    assert run41.eval_games == 256
    assert run41.reference_batch_samples == 524_288
    assert run41.pool_refresh_updates == 64
    assert run41.eval_every_samples == 64 * 65_536
    assert run41.checkpoint_every_samples == 16 * 65_536
    assert run41.model == campaign.model
    assert _sample_counts(run41) == (65_536, 16_384, 16)


def test_v1_update_clock_migrates_to_exact_equivalent_sample_clock():
    original = pilot_config()
    payload = original.to_dict()
    payload["version"] = 1
    payload.pop("eval_every_samples")
    payload.pop("checkpoint_every_samples")
    payload["eval_every_updates"] = 50
    payload["checkpoint_every_updates"] = 10
    payload.pop("reference_batch_samples")
    migrated = Run4Config.from_dict(payload)
    assert migrated.reference_batch_samples == original.actor_samples_per_update
    assert migrated.eval_every_samples == 50 * original.actor_samples_per_update
    assert migrated.checkpoint_every_samples == 10 * original.actor_samples_per_update


def test_scale_model_matches_published_parameter_scale():
    model = scale_model_config()
    assert (
        model.embed_dim,
        model.depth,
        model.num_heads,
        model.temporal_hidden,
    ) == (448, 7, 8, 512)
    params = N.init_actor(jax.random.PRNGKey(0), model)
    count = N.parameter_count(params)
    assert 14_500_000 <= count <= 16_500_000
