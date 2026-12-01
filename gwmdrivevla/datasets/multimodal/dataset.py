"""Conversation Dataset that deliberately stops before model tokenization."""

from ..config import normalized_config
from ..dataset_template import DatasetTemplate
from .reader import build_multimodal_reader


class MultimodalConversationDataset(DatasetTemplate):
    """Normalize UniDriveVLA AR/VQA records into the canonical sample schema.

    Prompt templates, chat templates, tokenization, and label masking belong to
    the model/processor layer.  This Dataset only resolves media and semantic
    conversation turns.
    """

    dataset_name = "multimodal_conversation"

    def __init__(self, config):
        value = normalized_config(config)
        value.setdefault("TASKS", {"LANGUAGE": {}})
        value.setdefault("INPUTS", ["IMAGES"])
        super().__init__(value)

    def build_reader(self, config):
        return build_multimodal_reader(config)
