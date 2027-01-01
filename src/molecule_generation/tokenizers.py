"""Token splitting and vocabularies for SMILES and SELFIES strings."""

from __future__ import annotations

import re
from collections.abc import Iterable

import selfies as sf

PAD, BOS, EOS, MASK = "<pad>", "<bos>", "<eos>", "<mask>"
SPECIALS = (PAD, BOS, EOS, MASK)
PAD_ID, BOS_ID, EOS_ID, MASK_ID = 0, 1, 2, 3

_SMILES_PATTERN = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?"
    r"|>|\*|\$|%[0-9]{2}|[0-9])"
)


def smiles_tokens(smiles: str) -> list[str]:
    """Split a SMILES string into atom, bond, branch and ring-closure tokens."""
    tokens = _SMILES_PATTERN.findall(smiles)
    if "".join(tokens) != smiles:
        raise ValueError(f"cannot tokenize SMILES {smiles!r}")
    return tokens


def selfies_tokens(text: str) -> list[str]:
    """Split a SELFIES string into its bracketed symbols."""
    return list(sf.split_selfies(text))


def tokenize(representation: str, text: str) -> list[str]:
    """Tokens of a string in the named representation, smiles or selfies."""
    if representation == "smiles":
        return smiles_tokens(text)
    if representation == "selfies":
        return selfies_tokens(text)
    raise ValueError(f"unknown representation {representation!r}")


class Vocabulary:
    """Token to id map with the four special tokens first."""

    def __init__(self, tokens: Iterable[str]):
        ordinary = sorted(set(tokens) - set(SPECIALS))
        self.itos = list(SPECIALS) + ordinary
        self.stoi = {token: i for i, token in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def covers(self, tokens: Iterable[str]) -> bool:
        """True when every token is in the vocabulary."""
        return all(token in self.stoi for token in tokens)

    def encode(self, tokens: list[str], length: int) -> list[int]:
        """Ids of the tokens, the end token, then padding up to length."""
        if len(tokens) + 1 > length:
            raise ValueError(f"{len(tokens)} tokens do not fit in {length} positions")
        ids = [self.stoi[token] for token in tokens] + [EOS_ID]
        return ids + [PAD_ID] * (length - len(ids))

    def decode(self, ids: Iterable[int]) -> list[str]:
        """Tokens before the first end or padding token."""
        tokens = []
        for i in ids:
            if i in (EOS_ID, PAD_ID):
                break
            tokens.append(self.itos[i])
        return tokens
