"""Native source readers; deliberately independent of every model package."""
from .jsonl import NativeJSONLReader

__all__ = ["NativeJSONLReader"]
