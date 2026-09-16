import copy

import pytest

from scripts.validation.prepare_navsim_train_dev import (
    front_asset,
    partition_logs,
    recording_id,
    source_overlay,
    validate_coverage,
    validate_filters,
)


def log_name(index, start=0, end=100):
    return f"2021.06.09.17.37.09_veh-{index:02d}_{start:05d}_{end:05d}"


def test_recording_group_prevents_adjacent_segment_leakage_and_is_order_independent():
    logs = [log_name(i, start, start + 100) for i in range(20) for start in (0, 100)]
    assignment = partition_logs(logs, 0.1, 0)
    assert assignment == partition_logs(list(reversed(logs)), 0.1, 0)
    assert len([v for v in assignment.values() if v == "dev"]) == 4
    for i in range(20):
        assert assignment[log_name(i)] == assignment[log_name(i, 100, 200)]
    assert assignment != partition_logs(logs, 0.1, 1)


@pytest.mark.parametrize("fraction", [0, 1, -0.1, float("nan"), float("inf"), True])
def test_invalid_fraction_rejected(fraction):
    with pytest.raises(ValueError, match="dev_fraction"):
        partition_logs([log_name(1), log_name(2)], fraction, 0)


def test_malformed_duplicate_and_single_recording_rejected():
    with pytest.raises(ValueError, match="recording/segment"):
        recording_id("some-log")
    with pytest.raises(ValueError, match="recording/segment"):
        recording_id(log_name(1, 100, 0))
    with pytest.raises(ValueError, match="Duplicate"):
        partition_logs([log_name(1), log_name(1)], 0.1, 0)
    with pytest.raises(ValueError, match="two independent"):
        partition_logs([log_name(1), log_name(1, 100, 200)], 0.1, 0)
    for seed in (-1, 2**32, True):
        with pytest.raises(ValueError, match="seed"):
            partition_logs([log_name(1), log_name(2)], 0.1, seed)


def test_official_test_is_excluded_at_token_log_and_recording_levels():
    train = {"log_names": [log_name(1)], "tokens": ["a"]}
    test = {"log_names": [log_name(2)], "tokens": ["b"]}
    validate_filters(train, test)
    for changed in (
        {**test, "tokens": ["a"]},
        {**test, "log_names": [log_name(1)]},
        {**test, "log_names": [log_name(1, 100, 200)]},
    ):
        with pytest.raises(ValueError, match="overlap"):
            validate_filters(train, changed)


def test_missing_duplicate_extra_or_misassigned_tokens_cannot_pass():
    assignment = {log_name(1): "train", log_name(2): "dev"}
    rows = [
        {"token": "a", "log_name": log_name(1), "fold": "train"},
        {"token": "b", "log_name": log_name(2), "fold": "dev"},
    ]
    validate_coverage(rows, ["a", "b"], assignment)
    for invalid in (rows[:1], rows + rows[:1], rows + [{**rows[0], "token": "c"}]):
        with pytest.raises(ValueError):
            validate_coverage(invalid, ["a", "b"], assignment)
    bad = copy.deepcopy(rows)
    bad[0]["fold"] = "dev"
    with pytest.raises(ValueError, match="wrong recording fold"):
        validate_coverage(bad, ["a", "b"], assignment)


def test_asset_checks_preserve_missing_files_and_do_not_claim_decode(tmp_path):
    log = log_name(1)
    relative = f"{log}/CAM_F0/image.jpg"
    assert front_asset(tmp_path, relative, log)["status"] == "unavailable"
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")
    assert front_asset(tmp_path, relative, log)["status"] == "unavailable"
    path.write_bytes(b"not an image; deliberately not decoded here")
    assert front_asset(tmp_path, relative, log)["status"] == "present_not_decoded"
    for bad in ("/absolute.jpg", f"{log}/CAM_F0/../../outside.jpg", "wrong/CAM_F0/a.jpg"):
        with pytest.raises(ValueError, match="Unexpected front-camera path"):
            front_asset(tmp_path, bad, log)


def test_export_does_not_inherit_navtest_label_or_stale_sample_cap(tmp_path):
    fields = {
        "num_history_frames": 4,
        "num_future_frames": 10,
        "frame_interval": 1,
        "has_route": True,
    }
    output = source_overlay("dev", [log_name(1)], ["a"], tmp_path, tmp_path, fields)
    assert output["DATA"]["NAME"] == "navsim"
    assert output["DATA"]["SPLIT"] == "dev"
    assert output["DATA"]["SOURCE"]["TYPE"] == "scene_log"
    assert output["DATA"]["SOURCE"]["TOKENS"] == ["a"]
    assert output["DATA"]["SOURCE"]["MAX_SCENES"] is None
    assert output["DATALOADER"] == {"MAX_SAMPLES": None, "SHUFFLE": False}
    assert "MODEL" not in output and "RUN" not in output
    with pytest.raises(ValueError, match="never navtest"):
        source_overlay("navtest", [log_name(1)], ["a"], tmp_path, tmp_path, fields)
