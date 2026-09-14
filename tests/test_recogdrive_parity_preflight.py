import hashlib
import json

import pytest

from scripts.parity.prepare_recogdrive_parity import (
    checked_asset,
    main,
    require_exact_tokens,
    select_tokens,
)


def test_selection_is_order_independent_and_does_not_touch_global_rng():
    import random

    tokens = [f"token-{index}" for index in range(150)]
    state = random.getstate()
    selected = select_tokens(tokens, 100, 0)
    assert random.getstate() == state
    assert len(set(selected)) == 100
    assert selected == select_tokens(list(reversed(tokens)), 100, 0)
    assert selected != select_tokens(tokens, 100, 1)


@pytest.mark.parametrize(
    "tokens,count,seed",
    [
        ([], 1, 0),
        (["a", "a"], 1, 0),
        ([""], 1, 0),
        ([1], 1, 0),
        (["a"], 2, 0),
        (["a"], 0, 0),
        (["a"], True, 0),
        (["a"], 1, -1),
        (["a"], 1, 2**32),
        (["a"], 1, True),
    ],
)
def test_invalid_selection_rejected(tokens, count, seed):
    with pytest.raises(ValueError):
        select_tokens(tokens, count, seed)


@pytest.mark.parametrize("actual", [["a"], ["a", "b", "c"], ["a", "b", "b"]])
def test_loader_cannot_silently_drop_add_or_repeat_tokens(actual):
    with pytest.raises(ValueError):
        require_exact_tokens(["a", "b"], actual)


def test_loader_order_is_separate_from_frozen_execution_order():
    require_exact_tokens(["a", "b"], ["b", "a"])


def test_asset_size_and_hash_checked_independently(tmp_path):
    path = tmp_path / "asset"
    path.write_bytes(b"abc")
    digest = hashlib.sha256(b"abc").hexdigest()
    assert checked_asset(path, (3, digest))["sha256"] == digest
    with pytest.raises(ValueError, match="size mismatch"):
        checked_asset(path, (4, digest))
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        checked_asset(path, (3, "0" * 64))
    with pytest.raises(FileNotFoundError):
        checked_asset(tmp_path / "absent")


def test_failed_run_leaves_explicit_manifest_and_cannot_overwrite(tmp_path):
    output = tmp_path / "output"
    args = []
    for name in ("source-root", "log-root", "sensor-root", "asset-root"):
        args.extend([f"--{name}", str(tmp_path)])
    args.extend(["--output-dir", str(output)])
    assert main(args) == 1
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert manifest["prepared_count"] == 0
    assert manifest["prediction_parity_run"] is False
    assert "FileNotFoundError" in manifest["error"]
    with pytest.raises(FileExistsError):
        main(args)
