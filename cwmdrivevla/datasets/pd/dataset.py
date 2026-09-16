"""Canonical PD adapter; storage and native context are reader-owned."""
from ..config import normalized_config
from ..dataset_template import DatasetTemplate
from .readers import NativeJSONLReader


class PDDataset(DatasetTemplate):
    dataset_name = "pd"

    def __init__(self, config):
        value = normalized_config(config)
        value.setdefault("INPUTS", ["IMAGES", "EGO", "NAVIGATION"])
        if "TASKS" not in value and "TARGETS" not in value:
            value["TASKS"] = {"PLANNING": {}}
        super().__init__(value)

    def build_reader(self, config):
        return NativeJSONLReader(config)

    @property
    def bucket_ids(self):
        return self.reader.bucket_ids

    @property
    def source_shard_ids(self):
        return self.reader.index.source_shard_ids

    def build_sample(self, fields):
        sample = super().build_sample(fields)
        sample["meta"].update(native_input=fields["native_input"], bucket=fields["bucket"])
        return sample
