from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PUBLIC_GUIDES = (ROOT / "README.md", *sorted((ROOT / "docs").glob("[0-7].*.md")))


def test_current_user_guides_expose_only_the_two_public_lifecycles():
    banned = {
        "tools/inference.py": "use tools/eval.py",
        "tools/inspect_dataset.py": "use scripts/inspect_dataset.py",
        "MODEL.OFFICIAL_CONFIG_FILE": "select a stable recipe or MODEL.CONFIG",
        "MODEL.WORKING_DIRECTORY": "use MODEL.ASSET_ROOT",
        "MODEL.CONFIG_ENV": "derive native environment internally",
    }
    failures = []
    for path in PUBLIC_GUIDES:
        text = path.read_text(encoding="utf-8")
        for old, replacement in banned.items():
            if old in text:
                failures.append(f"{path}: {old} ({replacement})")

    assert failures == []


def test_tools_directory_keeps_public_runners_and_sequence_helper():
    assert {path.name for path in (ROOT / "tools").glob("*.py")} == {
        "train.py",
        "eval.py",
        "train_test_sequence.py",
    }
