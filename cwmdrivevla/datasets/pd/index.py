"""Bounded row IO and explicit path relocation for native JSONL sources."""
import gzip
import glob
import json
import os
from pathlib import Path

from ..errors import DatasetConfigError, DatasetFormatError, MissingDataError


def open_rows(path):
    return gzip.open(path, "rb") if str(path).endswith(".gz") else open(path, "rb")


def read_row(stream, max_bytes):
    line = stream.readline(max_bytes + 1)
    if len(line) > max_bytes:
        raise DatasetFormatError("JSONL row exceeds MAX_RECORD_BYTES")
    if not line.strip():
        return None
    try:
        value = json.loads(line)
    except (ValueError, UnicodeError) as exc:
        raise DatasetFormatError("Invalid JSONL object") from exc
    if not isinstance(value, dict):
        raise DatasetFormatError("JSONL rows must be objects")
    return value


def split_name(value):
    name = str(value).lower()
    return {"training": "train", "val": "validation", "valid": "validation",
            "testing": "test"}.get(name, name)


class PathResolver:
    def __init__(self, source):
        self.sensor_root = Path(source.get("SENSOR_ROOT", "."))
        self.remaps = source.get("ROOT_REMAPS", [])
        if not isinstance(self.remaps, list) or any(
            not isinstance(item, dict) or not item.get("FROM") or not item.get("TO")
            for item in self.remaps
        ):
            raise DatasetConfigError("ROOT_REMAPS must be a list of {FROM, TO} mappings")

    def resolve(self, value, *, root=None):
        text = str(value).replace("\\", "/")
        for item in self.remaps:
            old = str(item["FROM"]).replace("\\", "/").rstrip("/")
            if text == old or text.startswith(old + "/"):
                text = str(item["TO"]).replace("\\", "/").rstrip("/") + text[len(old):]
                break
        path = Path(text)
        if not path.is_absolute():
            path = Path(root if root is not None else self.sensor_root) / path
        return path


class JSONLIndex:
    """O(rows) lightweight offsets/IDs; never retain whole training records.

    PATH is a filename/directory or ordered list. Directory FILE_PATTERN matches
    sort as in the source loader. Gzip uses uncompressed offsets.
    """
    def __init__(self, source, split):
        paths = discover_paths(source)
        self.max_bytes = int(source.get("MAX_RECORD_BYTES", 16 * 1024 * 1024))
        if self.max_bytes < 1:
            raise DatasetConfigError("MAX_RECORD_BYTES must be positive")
        self.entries, self.sample_ids, self.scene_ids, self.bucket_ids = [], [], [], []
        self.source_shard_ids = []
        seen = set()
        for raw_path in paths:
            path = Path(raw_path)
            if not path.is_file():
                raise MissingDataError(f"JSONL source not found: {path}")
            with open_rows(path) as stream:
                while True:
                    offset = stream.tell()
                    row = read_row(stream, self.max_bytes)
                    if row is None:
                        if stream.tell() == offset:
                            break
                        continue
                    token = row.get("id")
                    if token is None or not str(token):
                        raise DatasetFormatError("Native record requires nonempty id")
                    token = str(token)
                    if token in seen:
                        raise DatasetFormatError(f"Duplicate native id: {token}")
                    if row.get("split") is not None and split_name(row["split"]) != split_name(split):
                        raise DatasetFormatError(f"Record {token} split does not match configured split")
                    seen.add(token)
                    self.entries.append((path, offset))
                    self.sample_ids.append(token)
                    self.scene_ids.append(str(row.get("clip_id", token)))
                    self.bucket_ids.append(str(row.get("bucket", "default")))
                    self.source_shard_ids.append(str(path))
        if not self.entries:
            raise DatasetFormatError("Native JSONL source is empty")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, index):
        path, offset = self.entries[index]
        with open_rows(path) as stream:
            stream.seek(offset)
            return read_row(stream, self.max_bytes)


def discover_paths(source):
    configured = source.get("PATH")
    configured = configured if isinstance(configured, list) else [configured]
    if not configured or any(not path for path in configured):
        raise DatasetConfigError("SOURCE.PATH requires JSONL file/directory path(s)")
    paths, seen = [], set()
    for value in configured:
        path = Path(value)
        if path.is_dir():
            pattern = source.get("FILE_PATTERN")
            if not isinstance(pattern, str) or not pattern:
                raise DatasetConfigError("Directory SOURCE.PATH requires explicit FILE_PATTERN")
            matches = sorted(Path(item) for item in glob.glob(str(path / pattern), recursive=True) if Path(item).is_file())
            if not matches:
                raise MissingDataError(f"SOURCE.FILE_PATTERN matched no files in {path}")
        else:
            matches = [path]
        for match in matches:
            key = os.path.normcase(str(match.resolve()))
            if key in seen:
                raise DatasetFormatError(f"Duplicate source file: {match}")
            seen.add(key)
            paths.append(match)
    return paths
