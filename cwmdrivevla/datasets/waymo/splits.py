"""Waymo E2E split aliases used by the official AutoVLA preprocessing."""

WAYMO_SPLITS = {
    "train": "training",
    "training": "training",
    "val": "val",
    "validation": "val",
    "test": "test",
}


def official_split(value):
    name = str(value).lower()
    if name not in WAYMO_SPLITS:
        raise ValueError(f"Unsupported Waymo E2E split {value!r}; available: {sorted(WAYMO_SPLITS)}")
    return WAYMO_SPLITS[name]

