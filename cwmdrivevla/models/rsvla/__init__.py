"""RSVLA native model and action-space integration."""

from importlib import import_module

__all__ = [
    "ActionDecoderHead",
    "SeqMVModelConfig",
    "SeqMVModelWithQueryHead",
    "actions_to_trajectory",
    "build_action_space",
]


def __getattr__(name: str):
    if name in {"actions_to_trajectory", "build_action_space"}:
        return getattr(import_module(".action_space", __name__), name)
    if name in {"ActionDecoderHead", "SeqMVModelConfig", "SeqMVModelWithQueryHead"}:
        return getattr(import_module(".native", __name__), name)
    raise AttributeError(name)
