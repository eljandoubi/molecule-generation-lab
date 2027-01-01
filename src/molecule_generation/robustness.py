"""Random token strings and what the parsers make of them (claim S1)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
import selfies as sf

from molecule_generation.chem import parse_molecule


def random_strings(
    alphabet: Sequence[str], n: int, min_tokens: int, max_tokens: int, seed: int
) -> list[str]:
    """n strings with a uniform number of tokens, each token uniform in the alphabet."""
    rng = np.random.default_rng(seed)
    lengths = rng.integers(min_tokens, max_tokens + 1, size=n)
    return [
        "".join(alphabet[i] for i in rng.integers(0, len(alphabet), size=length))
        for length in lengths
    ]


def classify(representation: str, text: str) -> str:
    """valid, decoder_error, empty or rdkit_failure for one string."""
    smiles = text
    if representation == "selfies":
        try:
            smiles = sf.decoder(text)
        except sf.DecoderError:
            return "decoder_error"
    if smiles == "":
        return "empty"
    return "valid" if parse_molecule(smiles) is not None else "rdkit_failure"


def count_outcomes(representation: str, strings: Sequence[str]) -> dict[str, int]:
    """Number of strings in each outcome, all four keys always present."""
    counts = Counter(classify(representation, s) for s in strings)
    keys = ("valid", "decoder_error", "empty", "rdkit_failure")
    return {"strings": len(strings), **{k: counts.get(k, 0) for k in keys}}
