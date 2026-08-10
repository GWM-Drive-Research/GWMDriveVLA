"""NAVSIM Dataset orchestration over field-aware Reader backends."""

from ..dataset_template import DatasetTemplate
from .readers import build_navsim_reader


class NAVSIMDataset(DatasetTemplate):
    dataset_name = "navsim"

    def build_reader(self, config):
        return build_navsim_reader(config)
