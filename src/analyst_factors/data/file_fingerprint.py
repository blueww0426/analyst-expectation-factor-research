"""Streaming file hashes and exact row fingerprints."""

import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    """Hash file bytes without loading the entire file."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def row_fingerprint(values: tuple[str, ...]) -> bytes:
    """Hash parsed text cells without numeric conversion or whitespace changes."""
    payload = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).digest()
