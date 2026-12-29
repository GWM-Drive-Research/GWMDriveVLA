"""Read authorized PhysicalAI-AV clips or original raw offline NPZ exports."""
from pathlib import Path

from ..dataset_template import DatasetTemplate
from ..errors import DatasetConfigError, DatasetFormatError
from ..io import load_records


class PhysicalAIReader:
    source_type = "physicalai_av"

    def __init__(self, config):
        source = config.get("SOURCE", {})
        if not source.get("PATH"):
            raise DatasetConfigError("PhysicalAI SOURCE.PATH must name a real clip/time/navigation manifest")
        self.records = load_records(source["PATH"])
        self.root = Path(source.get("ROOT", Path(source["PATH"]).parent))
        self.sample_ids = tuple(str(r.get("sample_id", f"{r['clip_id']}_{r['t0_us']}")) for r in self.records)
        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise DatasetFormatError("Duplicate PhysicalAI sample IDs")
        self.scene_ids = tuple(str(r["clip_id"]) for r in self.records)
        self.sequence_ids = self.scene_ids

    def __len__(self):
        return len(self.records)

    def get(self, index, required_fields):
        row = self.records[index]
        fields = {"sample_id": self.sample_ids[index], "scene_id": self.scene_ids[index],
                  "timestamp": int(row["t0_us"]), "source": self.source_type,
                  "coordinate_system": "x_forward_y_left_z_up"}
        if "physicalai_native" in required_fields:
            nav = row.get("nav_text")
            if not isinstance(nav, str) or not nav.strip():
                raise DatasetFormatError("Explicit navigation is required; do not derive it from future labels")
            if "native_npz" in row:
                import numpy as np
                path = Path(row["native_npz"])
                if not path.is_absolute():
                    path = self.root / path
                with np.load(path, allow_pickle=False) as data:
                    native = {key: data[key].copy() for key in ("image_frames", "camera_indices", "absolute_timestamps", "ego_history_xyz", "ego_history_rot")}
                native["nav_text"] = [nav]
            else:
                from alpamayo2_edge.load_physical_aiavdataset import load_physical_aiavdataset
                native = load_physical_aiavdataset(row["clip_id"], t0_us=int(row["t0_us"]), nav_text=nav)
            fields["physicalai_native"] = native
        if "planning_annotation" in required_fields:
            annotation = row.get("planning_annotation")
            if not isinstance(annotation, dict):
                raise DatasetFormatError("Scoring requires real token-aligned planning_annotation; a demo clip is not a scored benchmark")
            fields["planning_annotation"] = annotation
        return fields


class PhysicalAIDataset(DatasetTemplate):
    dataset_name = "physicalai"

    def build_reader(self, config):
        return PhysicalAIReader(config)

    def build_sample(self, fields):
        sample = super().build_sample(fields)
        sample["features"]["physicalai"] = fields.get("physicalai_native")
        return sample
