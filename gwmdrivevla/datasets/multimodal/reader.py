"""Readers for LLaVA/UniDrive-style AR and VQA conversation exports."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ..errors import DatasetConfigError, DatasetFormatError
from ..io import load_records
from ..tasks.utils import first


_ROLE_ALIASES = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "system": "system",
}


def _source_config(config):
    source = config.get("SOURCE", {})
    if isinstance(source, str):
        source = {"PATH": source}
    if not isinstance(source, Mapping):
        raise DatasetConfigError("Multimodal SOURCE must be a path or mapping")
    return dict(source)


def _as_paths(value, root):
    if value is None:
        return []
    values = value if isinstance(value, (list, tuple)) else [value]
    paths = []
    for item in values:
        path = Path(str(item)).expanduser()
        if not path.is_absolute() and root is not None:
            path = root / path
        paths.append(path.as_posix())
    return paths


def _normalize_conversation(record):
    raw = first(record, "conversations", "conversation", "messages")
    if raw is None:
        question = first(record, "question", "instruction", "prompt")
        answer = first(record, "answer", "response", "output")
        raw = []
        if question is not None:
            raw.append({"role": "user", "content": question})
        if answer is not None:
            raw.append({"role": "assistant", "content": answer})
    if not isinstance(raw, (list, tuple)):
        raise DatasetFormatError("Conversation must be a sequence of turns")
    turns = []
    for index, turn in enumerate(raw):
        if not isinstance(turn, Mapping):
            raise DatasetFormatError(f"Conversation turn {index} must be a mapping")
        raw_role = str(first(turn, "role", "from", default="")).lower()
        role = _ROLE_ALIASES.get(raw_role)
        if role is None:
            raise DatasetFormatError(f"Unsupported conversation role {raw_role!r}")
        content = first(turn, "content", "value", "text")
        if content is None:
            raise DatasetFormatError(f"Conversation turn {index} has no content")
        turns.append({"role": role, "content": content})
    return turns


class MultimodalConversationReader:
    source_type = "multimodal_conversation"

    def __init__(self, config):
        self.config = config
        source = _source_config(config)
        configured_paths = source.get("PATHS", source.get("PATH"))
        if configured_paths is None:
            raise DatasetConfigError("Multimodal SOURCE.PATH or SOURCE.PATHS is required")
        paths = configured_paths if isinstance(configured_paths, (list, tuple)) else [configured_paths]
        self.records = []
        for path in paths:
            self.records.extend(load_records(path))
        self.root = Path(str(config.get("ROOT", source.get("ROOT", "")))).expanduser()
        if not str(self.root):
            self.root = None
        self.sample_ids = tuple(
            str(first(record, "id", "sample_id", "token", default=index))
            for index, record in enumerate(self.records)
        )

    def __len__(self):
        return len(self.records)

    def get(self, index, required_fields):
        record = self.records[index]
        sample_id = self.sample_ids[index]
        result = {
            "sample_id": sample_id,
            "source": str(first(record, "source", default=self.source_type)),
            "scene_id": first(record, "scene_id", "scene_token"),
            "timestamp": first(record, "timestamp"),
        }
        if "images" in required_fields:
            result["images"] = _as_paths(first(record, "images", "image"), self.root)
        if "language_annotation" in required_fields:
            conversation = _normalize_conversation(record)
            result["language_annotation"] = {
                "conversation": conversation,
                "instruction": first(record, "instruction", "prompt"),
                "question": first(record, "question"),
                "reasoning": first(record, "reasoning", "cot", "cot_output"),
                "answer": first(record, "answer", "response"),
                "future_action": first(record, "future_action", "fut_ego_action"),
                "sample_type": first(record, "sample_type", "data_type", default="conversation"),
            }
        return result


def build_multimodal_reader(config):
    source = _source_config(config)
    source_type = str(source.get("TYPE", "conversation")).lower()
    if source_type not in {"conversation", "json", "jsonl", "unidrive_ar", "vqa"}:
        raise DatasetConfigError(
            f"Unsupported multimodal SOURCE.TYPE {source_type!r}; "
            "expected conversation/json/jsonl/unidrive_ar/vqa"
        )
    return MultimodalConversationReader(config)
