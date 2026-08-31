import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from cwmdrivevla.datasets.errors import DatasetConfigError, MissingDataError
import cwmdrivevla.datasets.nuscenes.readers.opendrivevla_online as online_reader
from cwmdrivevla.datasets.nuscenes.readers.opendrivevla import OpenDriveVLAReader
from cwmdrivevla.datasets.nuscenes.readers.opendrivevla_online import (
    OpenDriveVLANuScenesOnlineSource,
)


def _write_pickle(path: Path, value) -> None:
    with path.open("wb") as stream:
        pickle.dump(value, stream)


class _FakeOnlineSource:
    def __init__(self) -> None:
        self.sample_ids = []

    def get(self, sample_id: str):
        self.sample_ids.append(sample_id)
        return {"img": f"native:{sample_id}", "img_metas": [{"token": sample_id}]}


class _DataContainer:
    def __init__(self, data):
        self._data = data


class _FakeOfficialDataset:
    def __init__(self):
        self.data_infos = [{"token": "sample-token"}]
        self.calls = []

    def get_data_info(self, index):
        self.calls.append(("get_data_info", index))
        return {"sample_idx": self.data_infos[index]["token"]}

    def pre_pipeline(self, value):
        self.calls.append(("pre_pipeline", value["sample_idx"]))

    def pipeline(self, value):
        self.calls.append(("pipeline", value["sample_idx"]))
        return {
            "img": "images",
            "img_metas": [
                _DataContainer(
                    {"sample_idx": value["sample_idx"], "box_type_3d": object()}
                )
            ],
            "l2g_r_mat": [np.eye(3, dtype=np.float32)],
            "l2g_t": [np.asarray([1.0, 2.0, 3.0], dtype=np.float32)],
            "timestamp": [np.float32(123.5)],
            "gt_lane_labels": "lane-labels",
            "gt_lane_masks": "lane-masks",
            "sdc_planning": "planning",
            "sdc_planning_mask": "planning-mask",
            "command": "command",
        }


class _OnlineReader(OpenDriveVLAReader):
    def _build_online_source(self):
        self.fake_online_source = _FakeOnlineSource()
        return self.fake_online_source


class OpenDriveVLAReaderModeTest(unittest.TestCase):
    def _config(self, directory: str, **source):
        root = Path(directory)
        annotation = root / "nuscenes_infos_temporal_val.pkl"
        _write_pickle(
            annotation,
            {"infos": [{"token": "sample-token", "timestamp": 1}]},
        )
        return {
            "ROOT": str(root / "nuscenes"),
            "ANN_FILE": str(annotation),
            **source,
        }

    def test_online_is_default_and_builds_native_feature_lazily(self):
        with TemporaryDirectory() as directory:
            reader = _OnlineReader(self._config(directory))

            self.assertEqual(reader.feature_mode, "online")
            self.assertFalse(hasattr(reader, "fake_online_source"))

            fields = reader.get(0, {"uniad_feature"})

            self.assertEqual(fields["uniad_feature"]["img"], "native:sample-token")
            self.assertEqual(reader.fake_online_source.sample_ids, ["sample-token"])

    def test_cache_mode_preserves_existing_feature_loading(self):
        with TemporaryDirectory() as directory:
            feature_root = Path(directory) / "features"
            feature_root.mkdir()
            _write_pickle(
                feature_root / "sample-token.pkl",
                {"result_track": {}, "result_seg": {}},
            )
            reader = OpenDriveVLAReader(
                self._config(
                    directory,
                    FEATURE_MODE="cache",
                    FEATURE_ROOT=str(feature_root),
                    FEATURE_TEMPLATE="{sample_id}.pkl",
                    FEATURE_REQUIRED=True,
                )
            )

            fields = reader.get(0, {"uniad_feature"})

            self.assertIn("result_track", fields["uniad_feature"])
            self.assertIn("result_seg", fields["uniad_feature"])

    def test_cache_mode_reports_missing_required_feature(self):
        with TemporaryDirectory() as directory:
            feature_root = Path(directory) / "features"
            feature_root.mkdir()
            reader = OpenDriveVLAReader(
                self._config(
                    directory,
                    FEATURE_MODE="cache",
                    FEATURE_ROOT=str(feature_root),
                    FEATURE_REQUIRED=True,
                )
            )

            with self.assertRaisesRegex(MissingDataError, "Required UniAD feature"):
                reader.get(0, {"uniad_feature"})

    def test_invalid_feature_mode_fails_during_construction(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(DatasetConfigError, "FEATURE_MODE"):
                OpenDriveVLAReader(
                    self._config(directory, FEATURE_MODE="download-from-private-cluster")
                )

    def test_online_mode_rejects_required_cache_configuration(self):
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(DatasetConfigError, "FEATURE_REQUIRED"):
                OpenDriveVLAReader(
                    self._config(
                        directory,
                        FEATURE_MODE="online",
                        FEATURE_ROOT=str(Path(directory) / "features"),
                        FEATURE_REQUIRED=True,
                    )
                )


class OpenDriveVLAOnlineSourceTest(unittest.TestCase):
    def test_online_source_resolves_only_the_bundled_recipe(self):
        resolved = online_reader.resolve_online_recipe(
            {"RECIPE": "uniad_stage1_track_map"}
        )

        self.assertTrue(resolved.is_file())
        self.assertEqual(resolved.name, "base_track_map.py")
        with self.assertRaisesRegex(DatasetConfigError, "ONLINE_CONFIG_FILE"):
            online_reader.resolve_online_recipe(
                {
                    "RECIPE": "uniad_stage1_track_map",
                    "ONLINE_CONFIG_FILE": "custom.py",
                }
            )
        with self.assertRaisesRegex(DatasetConfigError, "Unknown.*RECIPE"):
            online_reader.resolve_online_recipe({"RECIPE": "custom"})

    def test_runtime_builder_uses_stable_model_local_runtime_module(self):
        imported = []

        def record_import(name):
            imported.append(name)
            raise ImportError("stop after the lazy runtime import")

        with patch.object(
            online_reader, "import_module", side_effect=record_import
        ):
            with self.assertRaisesRegex(
                online_reader.MissingDependencyError,
                "bundled MMDetection3D stack",
            ):
                online_reader._build_official_runtime({})

        self.assertEqual(
            imported,
            ["cwmdrivevla.models.opendrivevla.official_runtime"],
        )

    def test_matches_official_test_item_packaging(self):
        dataset = _FakeOfficialDataset()
        converted = []

        def to_tensor(value):
            converted.append(value)
            return ("tensor", np.asarray(value).tolist())

        source = OpenDriveVLANuScenesOnlineSource(
            {},
            dataset=dataset,
            to_tensor=to_tensor,
            collate_native=lambda value: value,
        )

        result = source.get("sample-token")

        self.assertEqual(
            dataset.calls,
            [
                ("get_data_info", 0),
                ("pre_pipeline", "sample-token"),
                ("pipeline", "sample-token"),
            ],
        )
        self.assertEqual(result["img"], "images")
        self.assertEqual(result["l2g_t"], ("tensor", [1.0, 2.0, 3.0]))
        self.assertEqual(result["timestamp"], [np.float32(123.5)])
        self.assertNotIn("box_type_3d", result["img_metas"][0]._data)
        self.assertEqual(len(converted), 2)

    def test_unknown_sample_token_is_reported(self):
        source = OpenDriveVLANuScenesOnlineSource(
            {},
            dataset=_FakeOfficialDataset(),
            to_tensor=lambda value: value,
            collate_native=lambda value: value,
        )

        with self.assertRaisesRegex(MissingDataError, "unknown-token"):
            source.get("unknown-token")


if __name__ == "__main__":
    unittest.main()
