"""Native RSVLA query-model closure, without training-framework adapters."""

from importlib import import_module

__all__ = ["ActionDecoderHead", "SeqMVModelConfig", "SeqMVModelWithQueryHead"]


def __getattr__(name: str):
    if name == "SeqMVModelConfig":
        return import_module(".configs", __name__).SeqMVModelConfig
    if name in {"ActionDecoderHead", "SeqMVModelWithQueryHead"}:
        return getattr(import_module(".model_query", __name__), name)
    raise AttributeError(name)
