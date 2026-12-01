"""Semantic language supervision without model tokenization."""

from __future__ import annotations

from .utils import first, require_field


class LanguageTask:
    required_fields = frozenset({"language_annotation"})

    @staticmethod
    def build(fields, config):
        source = require_field(fields, "language_annotation")
        return {
            "instruction": first(source, "instruction", "prompt"),
            "question": first(source, "question"),
            "reasoning": first(source, "reasoning", "cot", "cot_output"),
            "answer": first(source, "answer", "response"),
            "conversation": first(source, "conversation", "conversations", "messages"),
            "future_action": first(source, "future_action", "fut_ego_action"),
            "sample_type": first(source, "sample_type", "data_type"),
        }
