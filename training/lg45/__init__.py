"""Public LG-45 model, history, replay, and bootstrap-training surface.

The specification remains cheap to import. JAX-backed objects are exposed
through lazy attributes so count and packaging tools can use the arithmetic
contract without initializing the training stack.
"""

from importlib import import_module

from training.lg45.spec import DEFAULT_SPEC, LG45Spec


_LAZY_EXPORTS = {
    "AuthenticatedDataset": ("training.lg45.replay", "AuthenticatedDataset"),
    "BCBatch": ("training.lg45.replay", "BCBatch"),
    "BCConfig": ("training.lg45.bc", "BCConfig"),
    "BCTrainState": ("training.lg45.bc", "BCTrainState"),
    "CheckpointFormatError": (
        "training.lg45.checkpoint",
        "CheckpointFormatError",
    ),
    "LG45ActorInputs": ("training.lg45.history", "LG45ActorInputs"),
    "LG45HistoryState": ("training.lg45.history", "LG45HistoryState"),
    "LG45Outputs": ("training.lg45.network", "LG45Outputs"),
    "RollingCheckpoint": ("training.lg45.checkpoint", "RollingCheckpoint"),
    "actor_forward": ("training.lg45.network", "actor_forward"),
    "init_actor": ("training.lg45.network", "init_actor"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    value = getattr(import_module(module_name), attribute)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_LAZY_EXPORTS})


__all__ = [
    "AuthenticatedDataset",
    "BCBatch",
    "BCConfig",
    "BCTrainState",
    "CheckpointFormatError",
    "DEFAULT_SPEC",
    "LG45ActorInputs",
    "LG45HistoryState",
    "LG45Outputs",
    "LG45Spec",
    "RollingCheckpoint",
    "actor_forward",
    "init_actor",
]
