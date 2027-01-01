"""Draw the fixed molecule subset shared by the four configurations."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from molecule_generation.chem import (
    canonical_smiles,
    selfies_to_smiles,
    smiles_to_selfies,
)
from molecule_generation.files import atomic
from molecule_generation.tokenizers import Vocabulary, tokenize

STAT_KEYS = (
    "processed",
    "failed",
    "long_smiles",
    "long_selfies",
    "long_union",
    "duplicate",
    "unseen_token",
    "kept",
)


class Entry(NamedTuple):
    """One molecule in both representations, from the same canonical SMILES."""

    smiles: str
    selfies: str


@dataclass
class Subset:
    train: list[Entry]
    val: list[Entry]
    test: list[Entry]
    stats: dict[str, int]


def load_zinc(path: Path) -> list[str]:
    """SMILES column of the ZINC250k file without the newline inside each field."""
    frame = pd.read_csv(path, keep_default_na=False)
    return frame["smiles"].str.rstrip("\n").tolist()


def subset_order(n_rows: int, seed: int) -> np.ndarray:
    """The order in which rows are processed."""
    return np.random.default_rng(seed).permutation(n_rows)


def process_row(raw: str) -> Entry | None:
    """Canonical SMILES and SELFIES of a row, None unless the round trip holds."""
    smiles = canonical_smiles(raw)
    if smiles is None:
        return None
    text = smiles_to_selfies(smiles)
    if text is None:
        return None
    back = selfies_to_smiles(text)
    if back is None or canonical_smiles(back) != smiles:
        return None
    return Entry(smiles, text)


def build_vocabulary(entries: Sequence[Entry], representation: str) -> Vocabulary:
    """Vocabulary of the tokens that occur in the entries."""
    tokens = set()
    for entry in entries:
        tokens.update(tokenize(representation, getattr(entry, representation)))
    return Vocabulary(tokens)


def draw_subset(
    raw_smiles: Sequence[str],
    order: Sequence[int],
    sizes: tuple[int, int, int],
    cap: int,
    on_progress: Callable[[int, int], None] | None = None,
) -> Subset:
    """Fill train, validation and test with the first qualifying rows in order."""
    n_train, n_val, n_test = sizes
    train: list[Entry] = []
    val: list[Entry] = []
    test: list[Entry] = []
    seen: set[str] = set()
    stats: Counter[str] = Counter(dict.fromkeys(STAT_KEYS, 0))
    vocabs: dict[str, Vocabulary] = {}
    for index in order:
        if len(test) == n_test:
            break
        stats["processed"] += 1
        if on_progress and stats["processed"] % 5000 == 0:
            on_progress(stats["processed"], len(train) + len(val) + len(test))
        entry = process_row(raw_smiles[index])
        if entry is None:
            stats["failed"] += 1
            continue
        long_smiles = len(tokenize("smiles", entry.smiles)) > cap
        long_selfies = len(tokenize("selfies", entry.selfies)) > cap
        stats["long_smiles"] += long_smiles
        stats["long_selfies"] += long_selfies
        if long_smiles or long_selfies:
            stats["long_union"] += 1
            continue
        if entry.smiles in seen:
            stats["duplicate"] += 1
            continue
        if len(train) < n_train:
            train.append(entry)
            seen.add(entry.smiles)
            continue
        if not vocabs:
            vocabs = {r: build_vocabulary(train, r) for r in ("smiles", "selfies")}
        if not all(
            vocabs[r].covers(tokenize(r, getattr(entry, r)))
            for r in ("smiles", "selfies")
        ):
            stats["unseen_token"] += 1
            continue
        seen.add(entry.smiles)
        (val if len(val) < n_val else test).append(entry)
    stats["kept"] = len(train) + len(val) + len(test)
    return Subset(train, val, test, dict(stats))


def write_subset(subset: Subset, path: Path) -> None:
    """Write the three parts to one csv file with a split column."""
    rows = [
        (split, entry.smiles, entry.selfies)
        for split in ("train", "val", "test")
        for entry in getattr(subset, split)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=["split", "smiles", "selfies"])
    with atomic(path) as partial:
        frame.to_csv(partial, index=False)


def read_subset(path: Path) -> Subset:
    """Read back what write_subset wrote (the statistics are not stored)."""
    frame = pd.read_csv(path, keep_default_na=False)
    parts = {
        split: [Entry(s, f) for s, f in zip(group.smiles, group.selfies, strict=True)]
        for split, group in frame.groupby("split", sort=False)
    }
    return Subset(parts["train"], parts["val"], parts["test"], {})


def encode_entries(
    entries: Sequence[Entry], representation: str, vocab: Vocabulary, length: int
) -> np.ndarray:
    """Token ids of every entry with end token and padding, shape (n, length)."""
    rows = [
        vocab.encode(tokenize(representation, getattr(entry, representation)), length)
        for entry in entries
    ]
    return np.asarray(rows, dtype=np.int64)
