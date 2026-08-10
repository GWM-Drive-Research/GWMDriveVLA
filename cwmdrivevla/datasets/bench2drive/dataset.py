"""Bench2Drive Dataset orchestration over official storage formats."""

from ..dataset_template import DatasetTemplate
from .readers import build_bench2drive_reader


class Bench2DriveDataset(DatasetTemplate):
    dataset_name = "bench2drive"

    def build_reader(self, config):
        return build_bench2drive_reader(config)

    @property
    def sample_weights(self):
        return getattr(self.reader, "sample_weights", ())

