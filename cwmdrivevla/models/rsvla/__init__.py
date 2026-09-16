"""RSVLA native model and action-space integration."""

from importlib import import_module

from .action_space import actions_to_trajectory, build_action_space

__all__ = [
    "ActionDecoderHead",
    "SeqMVModelConfig",
    "SeqMVModelWithQueryHead",
    "actions_to_trajectory",
    "build_action_space",
]


def __getattr__(name: str):
    if name in {"ActionDecoderHead", "SeqMVModelConfig", "SeqMVModelWithQueryHead"}:
        return getattr(import_module(".native", __name__), name)
    raise AttributeError(name)
