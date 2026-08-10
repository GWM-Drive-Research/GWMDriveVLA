"""nuScenes Dataset orchestration over field-aware Reader backends."""

from __future__ import annotations

from ..dataset_template import DatasetTemplate
from .readers import build_nuscenes_reader


class NuScenesDataset(DatasetTemplate):
    dataset_name = "nuscenes"

    def build_reader(self, config):
        return build_nuscenes_reader(config)
