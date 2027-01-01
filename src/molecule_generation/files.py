"""Result files: write one in a single move, and read back what a rerun can skip."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np


@contextmanager
def atomic(path: Path) -> Iterator[Path]:
    """Yield a sibling path to write, and move it onto path once the body is done."""
    partial = path.with_name(path.name + ".part")
    try:
        yield partial
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def write_json(path: Path, payload: Any) -> None:
    """Write payload as indented json in one move."""
    with atomic(path) as partial:
        partial.write_text(json.dumps(payload, indent=2) + "\n")


def write_npy(path: Path, array: np.ndarray) -> None:
    """Write an array in the npy format in one move."""
    with atomic(path) as partial, partial.open("wb") as handle:
        np.save(handle, array)


def readable(path: Path) -> bool:
    """True when the file is there and, for json and npy, can be read back."""
    if not path.exists():
        return False
    try:
        if path.suffix == ".json":
            json.loads(path.read_text())
        elif path.suffix == ".npy":
            np.load(path)
    except (OSError, ValueError, EOFError):
        return False
    return True
