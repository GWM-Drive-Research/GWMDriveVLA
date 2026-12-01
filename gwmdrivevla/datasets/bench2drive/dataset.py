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

    @property
    def bucket_ids(self):
        return getattr(self.reader, "bucket_ids", ())

    @property
    def source_shard_ids(self):
        return getattr(getattr(self.reader, "index", None), "source_shard_ids", ())

    def build_sample(self, fields):
        sample = super().build_sample(fields)
        if "native_input" in fields:
            sample["meta"].update(native_input=fields["native_input"], bucket=fields["bucket"])
        return sample

