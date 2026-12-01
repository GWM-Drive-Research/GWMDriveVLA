"""Identity of the released public LTF checkpoint."""

import hashlib
from pathlib import Path

EXPECTED_BYTES = 224560669
EXPECTED_SHA256 = "9c1a17651bb2cd8e2edf006ea45634432c38554a8f44e0714f64d11ea31f2c69"


def verify_checkpoint(path: str | Path) -> dict:
    path = Path(path).resolve(strict=True)
    size = path.stat().st_size
    if size != EXPECTED_BYTES:
        raise ValueError(f"public LTF checkpoint size {size}; expected {EXPECTED_BYTES}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    sha256 = digest.hexdigest()
    if sha256 != EXPECTED_SHA256:
        raise ValueError(f"public LTF checkpoint SHA-256 mismatch: {sha256}")
    return {"path": str(path), "bytes": size, "sha256": sha256}
