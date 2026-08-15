"""Run4: competition-native sparse self-play training.

Run4 is intentionally isolated from the frozen Atlas actor/checkpoint ABIs.  It
reuses the authoritative competition engine, wire observations, legality masks,
and action encoding while versioning the history, Transformer, optimizer, and
checkpoint formats independently.
"""

from training.run4.config import (
    CurriculumStage,
    Run4Config,
    Run4ModelConfig,
    campaign_config,
    default_curriculum,
    pilot_config,
    run41_campaign_config,
    scale_model_config,
)

__all__ = [
    "CurriculumStage",
    "Run4Config",
    "Run4ModelConfig",
    "campaign_config",
    "default_curriculum",
    "pilot_config",
    "run41_campaign_config",
    "scale_model_config",
]
