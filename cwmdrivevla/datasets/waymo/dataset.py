"""Waymo Dataset orchestration over official and exported formats."""

from ..dataset_template import DatasetTemplate
from .readers import build_waymo_reader


class WaymoDataset(DatasetTemplate):
    dataset_name = "waymo"

    def build_reader(self, config):
        return build_waymo_reader(config)

