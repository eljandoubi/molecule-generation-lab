"""Download a file and check its sha256 before keeping it."""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path


def sha256_of(path: Path) -> str:
    """Hex sha256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(url: str, dest: Path, sha256: str, timeout: float = 300.0) -> Path:
    """Download url to dest, keeping the file only when its sha256 matches."""
    if dest.exists() and sha256_of(dest) == sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as response:
        with open(partial, "wb") as out:
            shutil.copyfileobj(response, out)
    found = sha256_of(partial)
    if found != sha256:
        partial.unlink()
        raise ValueError(f"sha256 mismatch for {url}: expected {sha256}, got {found}")
    partial.replace(dest)
    return dest
