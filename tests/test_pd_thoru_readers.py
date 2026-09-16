"""Generated native-format fixtures: no private data or weights required."""
import copy
import gzip
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from cwmdrivevla.datasets import DATASETS, build_dataset, build_dataloader, build_ground_truth_dataset
from cwmdrivevla.datasets.errors import DatasetConfigError, DatasetFormatError, MissingDataError


CAMERAS = ["front", "front_left", "front_right", "left", "right", "rear_left", "rear_right"]
BASE_US = 1700000000123456


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


@pytest.fixture
def anchor_source(tmp_path):
    # Three historical instants at -.5/0/.5 s, anchor at .5 s; future rows
    # deliberately have unrelated speed to detect target leakage.
    rows = [dict(label_ts=BASE_US + i * 500000, ego_x=10 + i * .5,
                 ego_y=20., ego_theta=0., speed_mps=1. + i * .2,
                 steering_angle=.0123456789,
                 images={camera: f"images/{i}_{camera}.png" for camera in CAMERAS})
            for i in range(5)]
    sidecar = tmp_path / "clip_index.jsonl.gz"
    with gzip.open(sidecar, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    record = dict(id="turn__clip__anchor", clip_id="clip", frames_index=str(sidecar),
                  anchor_ts=BASE_US + 1000000, bucket="turn", speed_mps=1.23456789,
                  navi_info={"goal_category": [2], "distance_remain": 12.123456789},
                  waypoints=[[.5, 0.], [1., .1]],
                  waypoints_unicycle=[[.125, -.75], [.25, -.5]],
                  trafficlight_valid_int=1, trafficlight_colors_list=[0, 1, 2])
    path = tmp_path / "anchors.jsonl"
    write_jsonl(path, [record])
    config = dict(DATASET="pd", SPLIT="train", INPUTS=["IMAGES", "EGO", "NAVIGATION"],
                  SOURCE=dict(TYPE="anchor_jsonl", PATH=str(path), SENSOR_ROOT=str(tmp_path),
                              HISTORY_FRAMES=3, HISTORY_INTERVAL_SECONDS=.5,
                              NATIVE_INTERVAL_SECONDS=.5, CAMERAS=CAMERAS,
                              TEXT_HISTORY_FRAMES=2, TEXT_HISTORY_INTERVAL_SECONDS=.5),
                  TASKS={"PLANNING": {"FUTURE_STEPS": 2, "INTERVAL_SECONDS": .5}})
    return SimpleNamespace(config=config, record=record, path=path, rows=rows,
                           sidecar=sidecar, normalized_actions=record["waypoints_unicycle"])


def test_pd_thoru_are_discoverable():
    assert {"pd", "thoru"} <= set(DATASETS)


def test_anchor_reader_preserves_unicycle_supervision_and_history(anchor_source):
    sample = build_dataset(anchor_source.config)[0]
    assert set(sample) == {"meta", "sensors", "ego", "navigation", "features", "targets"}
    np.testing.assert_allclose(sample["ego"]["history"][:, :2], [[-1., 0.], [-.5, 0.], [0., 0.]])
    source = sample["targets"]["planning"]["source"]
    np.testing.assert_array_equal(source["waypoints_unicycle"], anchor_source.normalized_actions)
    np.testing.assert_array_equal(sample["targets"]["planning"]["trajectory"], np.asarray([[.5, 0], [1, .1]], np.float32))
    native = sample["meta"]["native_input"]
    assert "waypoints_unicycle" not in native and "waypoints" not in native
    assert sample["meta"]["bucket"] == source["bucket"] == "turn"
    assert sample["sensors"]["camera_names"] == CAMERAS
    assert len(native["image_paths"]) == 21
    assert native["image_paths"][7].endswith("1_front.png")
    np.testing.assert_allclose(native["text_history_xy"], [[-1, 0], [-.5, 0]])
    assert source["decode_context"]["speed_mps"] == 1.23456789
    assert source["decode_context"]["speed_mps_present"] is True
    assert native["ego_state"]["speed_mps"] == 1.4
    assert source["trafficlight_colors_list"] == [0, 1, 2]


def test_prepared_preserves_input_turns_not_answers(anchor_source):
    record = copy.deepcopy(anchor_source.record)
    record.update(system="exact system\n", images=[f"{i}_{camera}.png" for i in range(3) for camera in CAMERAS],
                  conversations=[{"from": "human", "value": "Historical Trajectory: (-1.123, 0.000)\n<image>"},
                                 {"from": "gpt", "value": "SECRET FUTURE ANSWER"}],
                  conversations_tl=[{"from": "human", "value": "Traffic input"},
                                    {"from": "gpt", "value": "red"}])
    write_jsonl(anchor_source.path, [record])
    config = copy.deepcopy(anchor_source.config)
    config["SOURCE"]["TYPE"] = "prepared_jsonl"
    config["DATASET"] = "ThoruDataset"
    sample = build_dataset(config)[0]
    native = sample["meta"]["native_input"]
    assert native["system"] == "exact system\n"
    assert native["conversations"] == record["conversations"][:1]
    assert native["conversations_tl"] == record["conversations_tl"][:1]
    assert "SECRET" not in json.dumps(native) and '"red"' not in json.dumps(native)
    assert sample["targets"]["planning"]["source"]["decode_context"]["native_input"]["conversations"] == record["conversations"][:1]


@pytest.mark.parametrize("offset,expected", [(-9999999, [0, 0, 0]), (750000, [0, 1, 2]), (9999999, [2, 3, 4])])
def test_nearest_timestamp_ties_later_and_head_clamps(anchor_source, offset, expected):
    anchor_source.record["anchor_ts"] = BASE_US + offset
    write_jsonl(anchor_source.path, [anchor_source.record])
    native = build_dataset(anchor_source.config)[0]["meta"]["native_input"]
    assert native["image_history_indices"] == expected


def test_missing_views_fill_same_camera_then_any(anchor_source):
    del anchor_source.rows[1]["images"]["front"]
    for row in anchor_source.rows:
        del row["images"]["rear_right"]
    with gzip.open(anchor_source.sidecar, "wt", encoding="utf-8") as stream:
        stream.write("".join(json.dumps(row) + "\n" for row in anchor_source.rows))
    native = build_dataset(anchor_source.config)[0]["meta"]["native_input"]
    assert native["image_paths"][7].endswith("0_front.png")
    assert native["image_paths"][6].endswith("0_front.png")
    anchor_source.config["SOURCE"]["MISSING_VIEW"] = "error"
    with pytest.raises(MissingDataError, match="view"):
        build_dataset(anchor_source.config)[0]


def test_gt_only_does_not_require_images_and_speed_absence_survives(anchor_source):
    del anchor_source.record["speed_mps"]
    write_jsonl(anchor_source.path, [anchor_source.record])
    for row in anchor_source.rows:
        row["images"] = {}
    with gzip.open(anchor_source.sidecar, "wt", encoding="utf-8") as stream:
        stream.write("".join(json.dumps(row) + "\n" for row in anchor_source.rows))
    sample = build_ground_truth_dataset({"DATA": anchor_source.config})[0]
    assert sample["sensors"]["images"] is None
    assert sample["targets"]["planning"]["source"]["decode_context"]["speed_mps_present"] is False
    assert sample["targets"]["planning"]["source"]["decode_context"]["speed_mps"] is None


@pytest.mark.parametrize("mutation,match", [("missing_id", "id"), ("duplicate_id", "Duplicate"),
    ("bad_timestamp", "timestamp"), ("horizon", "horizon"), ("missing_actions", "waypoints_unicycle"),
    ("split", "split"), ("nonfinite", "finite")])
def test_rejects_invalid_native_records(anchor_source, mutation, match):
    records = [copy.deepcopy(anchor_source.record)]
    if mutation == "missing_id": del records[0]["id"]
    if mutation == "duplicate_id": records *= 2
    if mutation == "bad_timestamp": records[0]["anchor_ts"] = "1.25"
    if mutation == "horizon": records[0]["waypoints_unicycle"] = [[0, 0]]
    if mutation == "missing_actions": del records[0]["waypoints_unicycle"]
    if mutation == "split": records[0]["split"] = "validation"
    if mutation == "nonfinite": records[0]["waypoints"][0][0] = float("nan")
    write_jsonl(anchor_source.path, records)
    with pytest.raises((DatasetFormatError, DatasetConfigError), match=match):
        build_dataset(anchor_source.config)[0]


def test_explicit_root_remap_and_no_filename_interval_guess(anchor_source):
    anchor_source.record["frames_index"] = "/old/clip_index.jsonl.gz"
    write_jsonl(anchor_source.path, [anchor_source.record])
    anchor_source.config["SOURCE"]["ROOT_REMAPS"] = [{"FROM": "/old", "TO": str(anchor_source.sidecar.parent)}]
    sample = build_dataset(anchor_source.config)[0]
    assert sample["targets"]["planning"]["interval_seconds"] == .5
    anchor_source.config["TASKS"]["PLANNING"]["INTERVAL_SECONDS"] = .1
    with pytest.raises(DatasetConfigError, match="interval"):
        build_dataset(anchor_source.config)[0]


def bucket_dataset(anchor_source):
    records = []
    for bucket, count in [("a", 3), ("b", 5)]:
        for index in range(count):
            row = dict(anchor_source.record, id=f"{bucket}{index}", bucket=bucket)
            records.append(row)
    write_jsonl(anchor_source.path, records)
    return build_dataset(anchor_source.config)


@pytest.mark.parametrize("policy,expected", [
    ("interleave_under", [3, 0, 4, 1, 2]),
    ("interleave_over", [3, 0, 4, 1, 2, 0, 5, 6, 7]),
    ("concat", list(range(8)))])
def test_native_bucket_mixing_matches_original_oracle(anchor_source, policy, expected):
    from cwmdrivevla.datasets.pd.sampling import NativeSourceSampler
    dataset = bucket_dataset(anchor_source)
    sampler = NativeSourceSampler(dataset, strategy=policy, probabilities=None if policy == "concat" else [.4, .6], bucket_order=["a", "b"], seed=17)
    assert list(sampler) == expected
    sampler.set_epoch(0)
    assert list(sampler) == expected


@pytest.mark.parametrize("strategy,expected", [
    ("interleave_under", [3, 0, 4, 1, 2]),
    ("interleave_over", [3, 0, 4, 1, 2, 0, 5, 6, 7]),
])
def test_unshuffled_interleave_does_not_change_rng_on_set_epoch(anchor_source, strategy, expected):
    from cwmdrivevla.datasets.pd.sampling import NativeSourceSampler
    sampler = NativeSourceSampler(bucket_dataset(anchor_source), strategy=strategy,
        probabilities=[.4, .6], bucket_order=["a", "b"], seed=17)
    sampler.set_epoch(1)
    assert list(sampler) == expected


def test_sampler_rank_delivery_epoch_and_limits(anchor_source):
    from cwmdrivevla.datasets.pd.sampling import NativeSourceSampler
    dataset = bucket_dataset(anchor_source)
    ranks = [NativeSourceSampler(dataset, seed=17, shuffle_buffer_size=3, rank=rank,
                                 world_size=3, training=True, max_samples=7) for rank in range(3)]
    sequences = [list(sampler) for sampler in ranks]
    assert [len(seq) for seq in sequences] == [2, 2, 2]
    assert len(set(sum(sequences, []))) == 6
    for sampler, first in zip(ranks, sequences):
        assert list(sampler) == first
        sampler.set_epoch(1)
    second = [list(sampler) for sampler in ranks]
    assert second != sequences
    assert second == [list(sampler) for sampler in ranks]
    evaluators = [NativeSourceSampler(dataset, rank=rank, world_size=3) for rank in range(3)]
    assert sorted(sum([list(sampler) for sampler in evaluators], [])) == list(range(8))


def test_loader_uses_epoch_sampler_and_workers_do_not_duplicate(anchor_source):
    bucket_dataset(anchor_source)
    config = {"DATA": anchor_source.config, "RUN": {"SEED": 17},
              "DATALOADER": {"TRAIN_SAMPLER": "rsvla_source", "NUM_WORKERS": 0, "MAX_SAMPLES": 7}}
    loader = build_dataloader(config, training=True)
    assert hasattr(loader.sampler, "set_epoch")
    assert len(list(loader.sampler)) == 7
    config["DATALOADER"]["NUM_WORKERS"] = 2
    worker_loader = build_dataloader(config, training=True)
    ids = [batch["meta"]["sample_id"][0] for batch in worker_loader]
    assert ids == list(loader.dataset.sample_ids)[:7]


def test_sampler_rejects_unsupported_policy(anchor_source):
    from cwmdrivevla.datasets.pd.sampling import NativeSourceSampler
    with pytest.raises(DatasetConfigError, match="strategy"):
        NativeSourceSampler(bucket_dataset(anchor_source), strategy="round_robin")


def test_interleave_without_probabilities_is_round_robin(anchor_source):
    from cwmdrivevla.datasets.pd.sampling import NativeSourceSampler
    sampler = NativeSourceSampler(bucket_dataset(anchor_source), strategy="interleave_under", bucket_order=["b", "a"])
    assert list(sampler) == [3, 0, 4, 1, 5, 2]


@pytest.mark.parametrize("order,probabilities", [(None, [.4, .6]), (["a"], None), (["a", "a"], None), (["a", "b"], [1, 0])])
def test_bucket_order_and_probabilities_are_explicit_and_valid(anchor_source, order, probabilities):
    from cwmdrivevla.datasets.pd.sampling import NativeSourceSampler
    with pytest.raises(DatasetConfigError):
        NativeSourceSampler(bucket_dataset(anchor_source), strategy="interleave_over", bucket_order=order, probabilities=probabilities)


def test_loader_limit_applies_after_mixing_and_rank_partition(anchor_source):
    bucket_dataset(anchor_source)
    anchor_source.config["SOURCE"].update(MIX_STRATEGY="interleave_over", BUCKET_ORDER=["a", "b"], INTERLEAVE_PROBS=[.4, .6])
    config = {"DATA": anchor_source.config, "RUN": {"SEED": 17},
              "DATALOADER": {"TRAIN_SAMPLER": "rsvla_source", "MAX_SAMPLES": 8}}
    loaders = [build_dataloader(config, training=True, distributed=SimpleNamespace(enabled=True, rank=rank, world_size=3)) for rank in range(3)]
    assert [list(loader.sampler) for loader in loaders] == [[3, 1], [0, 2], [4, 0]]
    assert [loader.sampler.dropped_tail for loader in loaders] == [2, 2, 2]
    assert [len(loader.dataset) for loader in loaders] == [8, 8, 8]


@pytest.mark.parametrize("case", ["unknown_strategy", "ignored_mixing", "validation_training", "double_horizon"])
def test_invalid_loader_and_horizon_settings_fail_loudly(anchor_source, case):
    config = {"DATA": anchor_source.config, "DATALOADER": {}}
    if case == "unknown_strategy": anchor_source.config["SOURCE"]["MIX_STRATEGY"] = "secret_policy"
    if case == "ignored_mixing": anchor_source.config["SOURCE"]["MIX_STRATEGY"] = "interleave_over"
    if case == "validation_training": anchor_source.config["SPLIT"] = "validation"
    if case == "double_horizon": anchor_source.config["SOURCE"]["HORIZON_N_FUTURE"] = 3
    with pytest.raises((DatasetConfigError, DatasetFormatError)):
        loader = build_dataloader(config, training=True)
        next(iter(loader))


def test_lossless_source_cannot_be_silently_resampled(anchor_source):
    anchor_source.config["SOURCE"]["HORIZON_N_FUTURE"] = 2
    anchor_source.config["TASKS"]["PLANNING"]["FUTURE_STEPS"] = 3
    with pytest.raises(DatasetConfigError, match="horizon"):
        build_dataset(anchor_source.config)[0]


def test_concat_rejects_ignored_probability_setting(anchor_source):
    from cwmdrivevla.datasets.pd.sampling import NativeSourceSampler
    with pytest.raises(DatasetConfigError, match="concat"):
        NativeSourceSampler(bucket_dataset(anchor_source), strategy="concat", probabilities=[.4, .6], bucket_order=["a", "b"])


def test_round_robin_requires_explicit_bucket_order(anchor_source):
    from cwmdrivevla.datasets.pd.sampling import NativeSourceSampler
    with pytest.raises(DatasetConfigError, match="BUCKET_ORDER"):
        NativeSourceSampler(bucket_dataset(anchor_source), strategy="interleave_under")


@pytest.mark.parametrize("strategy,epoch,expected", [
    ("concat", 0, [2, 3, 0, 5, 1, 7, 4, 6]),
    ("concat", 1, [5, 4, 3, 6, 1, 2, 0, 7]),
    ("interleave_under", 0, [4, 1, 0, 2, 3]),
    ("interleave_under", 1, [5, 4, 3, 0, 2, 6, 1]),
    ("interleave_over", 0, [4, 1, 3, 0, 0, 6, 7, 2, 5]),
    ("interleave_over", 1, [5, 4, 3, 0, 2, 7, 6, 1]),
])
def test_buffer_shuffle_and_epochs_match_hf_streaming_oracle(anchor_source, strategy, epoch, expected):
    # Independently executed datasets==3.2.0 server oracle, single-shard tuple
    # generators, source lengths 3/5, seed17, buffer3, no rank partition.
    from cwmdrivevla.datasets.pd.sampling import NativeSourceSampler
    sampler = NativeSourceSampler(bucket_dataset(anchor_source), strategy=strategy,
        bucket_order=["a", "b"], probabilities=None if strategy == "concat" else [.4, .6],
        seed=17, shuffle_buffer_size=3)
    sampler.set_epoch(epoch)
    assert list(sampler) == expected
    assert list(sampler) == expected


def test_concat_uses_explicit_bucket_order(anchor_source):
    from cwmdrivevla.datasets.pd.sampling import NativeSourceSampler
    sampler = NativeSourceSampler(bucket_dataset(anchor_source), bucket_order=["b", "a"])
    assert list(sampler) == [3, 4, 5, 6, 7, 0, 1, 2]


def test_native_sampler_shuffles_physical_files_before_buffer(anchor_source):
    from cwmdrivevla.datasets.pd.sampling import NativeSourceSampler
    first = anchor_source.path.parent / "shard-0.jsonl"
    second = anchor_source.path.parent / "shard-1.jsonl"
    write_jsonl(first, [dict(anchor_source.record, id="a0", bucket="a"), dict(anchor_source.record, id="a1", bucket="a")])
    write_jsonl(second, [dict(anchor_source.record, id="a2", bucket="a")])
    anchor_source.config["SOURCE"]["PATH"] = [str(first), str(second)]
    dataset = build_dataset(anchor_source.config)
    sampler = NativeSourceSampler(dataset, seed=17, shuffle_buffer_size=1, bucket_order=["a"])
    sampler.set_epoch(1)
    # Buffer1 preserves its input sequence. The copied epoch1 generator swaps
    # the two physical files, so the final-row shard precedes the two-row shard.
    assert list(sampler) == [2, 0, 1]
    unshuffled = NativeSourceSampler(dataset, seed=17, bucket_order=["a"])
    unshuffled.set_epoch(1)
    assert list(unshuffled) == [0, 1, 2]


@pytest.mark.parametrize("strategy,epoch,expected", [
    ("concat", 0, ["a2", "a3", "a0", "b0", "a1", "b4", "a4", "b1", "b2", "b3"]),
    ("concat", 1, ["b2", "b1", "b0", "b3", "a3", "a4", "b4", "a0", "a2", "a1"]),
    ("interleave_under", 0, ["b3", "a1", "b0", "a3", "a0", "b1", "b2", "a2", "b4"]),
    ("interleave_under", 1, ["b2", "b1", "b0", "a2", "a4", "b4", "b3", "a3"]),
    ("interleave_over", 0, ["b3", "a1", "b0", "a3", "a0", "b1", "a2", "b2", "a4", "b4"]),
    ("interleave_over", 1, ["b2", "b1", "b0", "a2", "a4", "b4", "a3", "a0", "b3", "a1"]),
])
def test_multi_file_bucket_shuffle_matches_hf_streaming_oracle(anchor_source, strategy, epoch, expected):
    from cwmdrivevla.datasets.pd.sampling import NativeSourceSampler
    paths = []
    for bucket, shards in [("a", [(0, 1), (2, 3, 4)]), ("b", [(0,), (1, 2), (3, 4)])]:
        for shard_index, rows in enumerate(shards):
            path = anchor_source.path.parent / f"{bucket}-shard-{shard_index}.jsonl"
            write_jsonl(path, [dict(anchor_source.record, id=f"{bucket}{i}", bucket=bucket) for i in rows])
            paths.append(str(path))
    anchor_source.config["SOURCE"]["PATH"] = paths
    dataset = build_dataset(anchor_source.config)
    sampler = NativeSourceSampler(dataset, strategy=strategy, bucket_order=["a", "b"],
        probabilities=None if strategy == "concat" else [.4, .6], seed=17, shuffle_buffer_size=3)
    sampler.set_epoch(epoch)
    assert [dataset.sample_ids[i] for i in sampler] == expected
    assert [dataset.sample_ids[i] for i in sampler] == expected


def test_directory_pattern_sorts_files_and_preserves_path_list_order(anchor_source):
    root = anchor_source.path.parent / "clips"
    root.mkdir()
    nested = root / "nested"
    nested.mkdir()
    write_jsonl(root / "z__P03_clip.jsonl", [dict(anchor_source.record, id="z")])
    write_jsonl(nested / "a__P03_clip.jsonl", [dict(anchor_source.record, id="a")])
    write_jsonl(root / "excluded.jsonl", [dict(anchor_source.record, id="excluded")])
    anchor_source.config["SOURCE"].update(PATH=[str(anchor_source.path), str(root)], FILE_PATTERN="**/*__P03_*.jsonl")
    ds = build_dataset(anchor_source.config)
    assert ds.sample_ids == (anchor_source.record["id"], "a", "z")


@pytest.mark.parametrize("case,match", [("duplicate", "Duplicate.*file"), ("empty", "matched no"), ("missing_pattern", "FILE_PATTERN")])
def test_directory_and_duplicate_file_errors_are_explicit(anchor_source, case, match):
    if case == "duplicate":
        anchor_source.config["SOURCE"]["PATH"] = [str(anchor_source.path), str(anchor_source.path)]
    else:
        anchor_source.config["SOURCE"]["PATH"] = str(anchor_source.path.parent)
        if case == "empty": anchor_source.config["SOURCE"]["FILE_PATTERN"] = "nonexistent_*.jsonl"
    with pytest.raises((DatasetConfigError, DatasetFormatError, MissingDataError), match=match):
        build_dataset(anchor_source.config)


def test_default_horizon_does_not_infer_from_annotations(anchor_source):
    anchor_source.config["TASKS"]["PLANNING"].pop("FUTURE_STEPS")
    with pytest.raises(DatasetFormatError, match="horizon"):
        build_dataset(anchor_source.config)[0]


def test_eval_limit_is_physical_not_oversampled(anchor_source):
    bucket_dataset(anchor_source)
    anchor_source.config["SPLIT"] = "validation"
    anchor_source.config["SOURCE"].update(MIX_STRATEGY="interleave_over", BUCKET_ORDER=["a", "b"], INTERLEAVE_PROBS=[.4, .6])
    config = {"DATA": anchor_source.config, "DATALOADER": {"MAX_SAMPLES": 7, "TRAIN_SAMPLER": "rsvla_source"}}
    ids = []
    for rank in range(3):
        loader = build_dataloader(config, distributed=SimpleNamespace(enabled=True, rank=rank, world_size=3))
        ids.extend(loader.dataset.sample_ids[index] for index in loader.sampler)
    assert len(ids) == len(set(ids)) == 7
    assert set(ids) == {"a0", "a1", "a2", "b0", "b1", "b2", "b3"}
    assert len(build_ground_truth_dataset(config)) == 7


def test_no_future_annotation_required_when_targets_disabled(anchor_source):
    for key in ("waypoints", "waypoints_unicycle", "trafficlight_colors_list"):
        del anchor_source.record[key]
    write_jsonl(anchor_source.path, [anchor_source.record])
    anchor_source.config["TASKS"] = {}
    sample = build_dataset(anchor_source.config)[0]
    assert sample["targets"] == {}
    assert sample["meta"]["native_input"]["text_history_xy"] == [[-1., 0.], [-.5, 0.]]


@pytest.mark.parametrize("dataset_name", ["pd", "thoru"])
def test_targets_alias_disables_future_annotations(anchor_source, dataset_name):
    anchor_source.config["DATASET"] = dataset_name
    anchor_source.config.pop("TASKS")
    anchor_source.config["TARGETS"] = {}
    for key in ("waypoints", "waypoints_unicycle"):
        del anchor_source.record[key]
    write_jsonl(anchor_source.path, [anchor_source.record])
    sample = build_dataset(anchor_source.config)[0]
    assert sample["targets"] == {}
    assert sample["meta"]["native_input"]["text_history_xy"] == [[-1., 0.], [-.5, 0.]]


@pytest.mark.parametrize("dataset_name", ["pd", "thoru"])
def test_targets_alias_preserves_planning_horizon_and_interval(anchor_source, dataset_name):
    anchor_source.config["DATASET"] = dataset_name
    anchor_source.config["TARGETS"] = anchor_source.config.pop("TASKS")
    sample = build_dataset(anchor_source.config)[0]
    target = sample["targets"]["planning"]
    assert target["trajectory"].shape == (2, 2)
    assert target["interval_seconds"] == .5
    assert target["horizon_seconds"] == 1.
    assert sample["meta"]["native_input"]["render_config"]["horizon_n_future"] == 2
    np.testing.assert_array_equal(target["source"]["waypoints_unicycle"], anchor_source.normalized_actions)


@pytest.mark.parametrize("dataset_name", ["pd", "thoru"])
def test_targets_alias_interval_mismatch_is_not_ignored(anchor_source, dataset_name):
    anchor_source.config["DATASET"] = dataset_name
    anchor_source.config["TARGETS"] = anchor_source.config.pop("TASKS")
    anchor_source.config["SOURCE"]["HORIZON_N_FUTURE"] = 2
    anchor_source.config["TARGETS"]["PLANNING"]["INTERVAL_SECONDS"] = .1
    with pytest.raises(DatasetConfigError, match="interval"):
        build_dataset(anchor_source.config)[0]


@pytest.mark.parametrize("dataset_name", ["pd", "thoru"])
def test_explicit_tasks_still_takes_precedence_over_targets_alias(anchor_source, dataset_name):
    anchor_source.config["DATASET"] = dataset_name
    anchor_source.config["TARGETS"] = anchor_source.config["TASKS"]
    anchor_source.config["TASKS"] = {}
    for key in ("waypoints", "waypoints_unicycle"):
        del anchor_source.record[key]
    write_jsonl(anchor_source.path, [anchor_source.record])
    assert build_dataset(anchor_source.config)[0]["targets"] == {}


def test_case_sensitive_remaps_are_values_not_normalized_keys(anchor_source):
    anchor_source.record["frames_index"] = "/OldCase/clip_index.jsonl.gz"
    write_jsonl(anchor_source.path, [anchor_source.record])
    anchor_source.config["SOURCE"]["ROOT_REMAPS"] = [dict(FROM="/OldCase", TO=str(anchor_source.sidecar.parent))]
    assert build_dataset(anchor_source.config)[0]["meta"]["sample_id"] == anchor_source.record["id"]
    anchor_source.config["SOURCE"]["ROOT_REMAPS"][0]["FROM"] = "/oldcase"
    with pytest.raises(MissingDataError):
        build_dataset(anchor_source.config)[0]


def test_sidecar_lru_is_bounded_and_missing_view_skip_is_rejected(anchor_source):
    dataset = build_dataset(anchor_source.config)
    dataset[0]
    for index in range(3):
        other = anchor_source.path.parent / f"sidecar-{index}.jsonl.gz"
        other.write_bytes(anchor_source.sidecar.read_bytes())
        dataset.reader.history.load(other)
    assert len(dataset.reader.history.cache) == 2
    anchor_source.config["SOURCE"]["MISSING_VIEW"] = "skip"
    with pytest.raises(DatasetConfigError, match="rank"):
        build_dataset(anchor_source.config)


def test_original_anchor_reward_context_fallback_stays_in_targets(anchor_source):
    anchor_source.rows[2]["reward_context"] = {"future_collision": [False, True]}
    with gzip.open(anchor_source.sidecar, "wt", encoding="utf-8") as stream:
        stream.write("".join(json.dumps(row) + "\n" for row in anchor_source.rows))
    sample = build_dataset(anchor_source.config)[0]
    assert sample["targets"]["planning"]["source"]["reward_context"] == {"future_collision": [False, True]}
    assert "future_collision" not in json.dumps(sample["meta"]["native_input"])
    anchor_source.record["reward_context"] = {"original_record": True}
    write_jsonl(anchor_source.path, [anchor_source.record])
    sample = build_dataset(anchor_source.config)[0]
    assert sample["targets"]["planning"]["source"]["reward_context"] == {"original_record": True}


def test_gzip_main_index_order_and_bounded_rows(anchor_source):
    first = anchor_source.path.parent / "First.jsonl.gz"
    second = anchor_source.path.parent / "Second.jsonl"
    with gzip.open(first, "wt", encoding="utf-8") as stream:
        stream.write("\n" + json.dumps(dict(anchor_source.record, id="first")) + "\n")
    write_jsonl(second, [dict(anchor_source.record, id="second")])
    anchor_source.config["SOURCE"]["PATH"] = [str(second), str(first)]
    ds = build_dataset(anchor_source.config)
    assert ds.sample_ids == ("second", "first")
    assert ds[1]["meta"]["sample_id"] == "first"
    anchor_source.config["SOURCE"]["MAX_RECORD_BYTES"] = 50
    with pytest.raises(DatasetFormatError, match="MAX_RECORD_BYTES"):
        build_dataset(anchor_source.config)


def test_rotated_world_coordinates_and_separate_text_stride(anchor_source):
    for i, row in enumerate(anchor_source.rows):
        row.update(ego_x=10, ego_y=20 + i * .5, ego_theta=np.pi / 2)
    with gzip.open(anchor_source.sidecar, "wt", encoding="utf-8") as stream:
        stream.write("".join(json.dumps(row) + "\n" for row in anchor_source.rows))
    anchor_source.config["SOURCE"].update(TEXT_HISTORY_FRAMES=1, TEXT_HISTORY_INTERVAL_SECONDS=1.)
    sample = build_dataset(anchor_source.config)[0]
    np.testing.assert_allclose(sample["ego"]["history"], [[-1, 0], [-.5, 0], [0, 0]], atol=1e-12)
    np.testing.assert_allclose(sample["meta"]["native_input"]["text_history_xy"], [[-1, 0]], atol=1e-12)


@pytest.mark.parametrize("case", ["duplicate", "float", "unsorted", "row_limit", "byte_limit"])
def test_sidecar_rejects_invalid_timestamps_and_bound_overruns(anchor_source, case):
    if case == "duplicate": anchor_source.rows[1]["label_ts"] = anchor_source.rows[0]["label_ts"]
    if case == "float": anchor_source.rows[1]["label_ts"] = 1.5
    if case == "unsorted": anchor_source.rows.reverse()
    if case == "row_limit": anchor_source.config["SOURCE"]["MAX_SIDECAR_ROWS"] = 2
    if case == "byte_limit": anchor_source.config["SOURCE"]["MAX_SIDECAR_BYTES"] = 100
    with gzip.open(anchor_source.sidecar, "wt", encoding="utf-8") as stream:
        stream.write("".join(json.dumps(row) + "\n" for row in anchor_source.rows))
    with pytest.raises(DatasetFormatError):
        build_dataset(anchor_source.config)[0]


def test_controlled_original_history_expander_matches_reader(anchor_source):
    source_root = os.environ.get("RSVLA_SOURCE_ROOT")
    if not source_root:
        pytest.skip("Optional source oracle: set RSVLA_SOURCE_ROOT to read-only original checkout")
    # Private source is test-only, isolated in a child interpreter, never a
    # production import and never a leaked sys.modules stub/path mutation.
    script = '''
import importlib.util, json, pathlib, sys
root = pathlib.Path(sys.argv[1]); sys.path.insert(0, str(root))
path = root / "project/FlexDrive/flexdrive/llamafactory_integration/history_expander.py"
spec = importlib.util.spec_from_file_location("history_oracle", path)
module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module; spec.loader.exec_module(module)
# Supplied self-contained equivalent avoids missing private data.gd_navi_info.
# This oracle uses fixed_width=False; original history and slim renderer run.
from pd_data.tools.navigation_sentence_from_navi_fields import build_navigation_sentence_from_fields
module.build_navigation_sentence_from_fields = lambda fields, **kwargs: build_navigation_sentence_from_fields(fields)
record = json.loads(pathlib.Path(sys.argv[2]).read_text())
cfg = module.HistoryConfig(enable=True, view_order=tuple(json.loads(sys.argv[3])), history_len=3,
    history_dt_seconds=.5, native_dt_seconds=.5, horizon_n_future=2,
    traj_text_history_len=2, traj_text_history_dt_seconds=.5, query_head_slim=True)
out = module.HistoryExpander(cfg).expand(record)
print(json.dumps({"images": out["images"], "user": out["conversations"][0]["value"]}))
'''
    result = subprocess.run([sys.executable, "-c", script, source_root, str(anchor_source.path), json.dumps(CAMERAS)],
                            capture_output=True, text=True, check=True)
    oracle = json.loads(result.stdout)
    native = build_dataset(anchor_source.config)[0]["meta"]["native_input"]
    assert native["image_paths"] == [(anchor_source.path.parent / path).as_posix() for path in oracle["images"]]
    assert "(-1.00,0.00), (-0.50,0.00)" in oracle["user"]
    assert "Current navigation: In approximately 12 meters, turn left" in oracle["user"]
    assert native["navi_info"] == {"goal_category": [2], "distance_remain": 12.123456789}
    np.testing.assert_allclose(native["text_history_xy"], [[-1, 0], [-.5, 0]])
