import copy

import pytest
import torch

from scripts.parity.audit_recogdrive_reference import (
    AGENT_PATH,
    SOURCE_TREE,
    audit_source,
    git_blob_digest,
    strict_planner_state,
)


def source_fixture(tmp_path):
    path = tmp_path / AGENT_PATH
    path.parent.mkdir(parents=True)
    content = b"# reference fixture, not the real Agent\n"
    path.write_bytes(content)
    tree = {
        "sha": SOURCE_TREE,
        "truncated": False,
        "tree": [
            {"path": AGENT_PATH, "type": "blob", "mode": "100644", "sha": git_blob_digest(content)}
        ],
    }
    return path, tree


def test_source_audit_accepts_exact_bytes_but_rejects_changed_or_missing_source(tmp_path):
    path, tree = source_fixture(tmp_path)
    assert audit_source(tmp_path, tree)["python_count"] == 1
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="blob mismatch"):
        audit_source(tmp_path, tree)
    path.unlink()
    with pytest.raises(ValueError, match="FileNotFoundError"):
        audit_source(tmp_path, tree)


def test_source_audit_rejects_incomplete_or_wrong_pin_and_unsafe_entries(tmp_path):
    _, tree = source_fixture(tmp_path)
    for key, value in (("sha", "wrong"), ("truncated", True)):
        bad = copy.deepcopy(tree)
        bad[key] = value
        with pytest.raises(ValueError, match="complete pinned"):
            audit_source(tmp_path, bad)
    for path in ("../outside.py", "/outside.py"):
        bad = copy.deepcopy(tree)
        bad["tree"][0]["path"] = path
        with pytest.raises(ValueError, match="Unsafe"):
            audit_source(tmp_path, bad)
    bad = copy.deepcopy(tree)
    bad["tree"].append(bad["tree"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        audit_source(tmp_path, bad)


def test_source_audit_rejects_shadow_python_and_symlinks(tmp_path):
    path, tree = source_fixture(tmp_path)
    extra = path.parent / "extra.py"
    extra.write_bytes(b"# shadow module")
    with pytest.raises(ValueError, match="Unexpected reference Python"):
        audit_source(tmp_path, tree)
    extra.unlink()
    saved = path.read_bytes()
    path.unlink()
    outside = tmp_path / "outside.txt"
    outside.write_bytes(saved)
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes or aliases"):
        audit_source(tmp_path, tree)


def test_checkpoint_coverage_does_not_filter_missing_extra_or_mismatched_keys():
    state = {"agent.action_head.weight": torch.ones(2, 3)}
    expected = {"weight": torch.zeros(2, 3)}
    assert torch.equal(strict_planner_state(state, expected)["weight"], state[next(iter(state))])
    for bad in (
        {},
        {"weight": torch.ones(2, 3)},
        {"agent.action_head.weight": "not a tensor"},
        {"agent.action_head.extra": torch.ones(2, 3)},
        {"agent.action_head.weight": torch.ones(3, 2)},
    ):
        with pytest.raises(ValueError):
            strict_planner_state(bad, expected)
    with pytest.raises(ValueError, match="extra"):
        strict_planner_state({**state, "agent.action_head.extra": torch.ones(1)}, expected)
