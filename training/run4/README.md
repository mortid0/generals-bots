# Frozen Run4 reference

This is a dependency-closed subset of the predecessor trainer retained for its
history construction, rollout/reset semantics, PPO/EMA utilities, immutable
pooling, exact-resume checkpointing, replay reconstruction, evaluation, and
export patterns.

New implementation belongs in `training/lg45/`. Do not add Run41-Run44 recovery
or campaign conditionals here. Remove this directory after equivalent LG-45
tests pass and its useful mechanisms have been ported.
