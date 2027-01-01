"""Constants of the protocol and the loaders shared by the experiment scripts."""

from __future__ import annotations

import platform
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from molecule_generation import autoregressive, diffusion
from molecule_generation.data import (
    Subset,
    build_vocabulary,
    encode_entries,
    read_subset,
)
from molecule_generation.metrics import Reference, build_reference
from molecule_generation.models import Transformer
from molecule_generation.tokenizers import PAD_ID, Vocabulary
from molecule_generation.train import LossFn

ROOT = Path(__file__).resolve().parents[2]

SUBSET_SEED = 0
SUBSET_SIZES = (50_000, 5_000, 5_000)
CAP = 56
LENGTH = CAP + 1

REPRESENTATIONS = ("smiles", "selfies")
FAMILIES = ("autoregressive", "diffusion")
SEEDS = (0, 1, 2)

BATCH_SIZE = 64
STEPS = 1200
PILOT_STEPS = 300
PILOT_SEED = 100
PILOT_RATES = (1e-3, 3e-3)

SAMPLES = 10_000
DIFFUSION_STEPS = 32
TEMPERATURES = (0.7, 0.85, 1.0, 1.15)
SWEEP_SAMPLES = 2_000
STEP_COUNTS = (8, 16, 32, 64, 128)
NLL_DRAWS = 8
DIVERSITY_SAMPLES = 2_000
BOOTSTRAPS = 2_000
STATS_SEED = 0

SAMPLING_SEED = 1000
NLL_SEED = 2000

ROBUSTNESS_STRINGS = 10_000
ROBUSTNESS_TOKENS = (5, 40)
ROBUSTNESS_SEED = 0
PROPERTY_ROWS = 1_000


def config_name(representation: str, family: str) -> str:
    """Short name of a configuration, used in file names and tables."""
    return f"{representation}-{'ar' if family == 'autoregressive' else 'diffusion'}"


def library_versions(names: Sequence[str]) -> dict[str, str]:
    """Python and the version of each installed distribution, as pip sees it."""
    # Not the __version__ attribute: selfies 2.2.0 still carries 2.1.1 in its own.
    return {"python": platform.python_version()} | {n: version(n) for n in names}


CONFIGS = [(r, f) for r in REPRESENTATIONS for f in FAMILIES]


@dataclass
class Corpus:
    subset: Subset
    vocabs: dict[str, Vocabulary]
    ids: dict[str, dict[str, Tensor]]

    def tensor(self, representation: str, split: str) -> Tensor:
        return self.ids[representation][split]


def load_corpus(path: Path | None = None) -> Corpus:
    """Read the fixed subset, build both vocabularies and encode every split."""
    subset = read_subset(path or ROOT / "data" / "subset.csv")
    vocabs = {r: build_vocabulary(subset.train, r) for r in REPRESENTATIONS}
    ids = {
        r: {
            split: torch.from_numpy(
                encode_entries(getattr(subset, split), r, vocabs[r], LENGTH)
            )
            for split in ("train", "val", "test")
        }
        for r in REPRESENTATIONS
    }
    return Corpus(subset, vocabs, ids)


def reference_of(corpus: Corpus) -> Reference:
    """Training smiles and scaffolds, and the test properties, for the metrics."""
    train = [entry.smiles for entry in corpus.subset.train]
    test = [entry.smiles for entry in corpus.subset.test]
    return build_reference(train, test)


def build_model(family: str, vocab_size: int, seed: int) -> Transformer:
    """A freshly initialised model of the family; the seed fixes the weights."""
    torch.manual_seed(seed)
    return Transformer(vocab_size, LENGTH, causal=family == "autoregressive")


def load_model(family: str, vocab_size: int, seed: int, path: Path) -> Transformer:
    """A model of the family with the weights saved at path."""
    model = build_model(family, vocab_size, seed)
    model.load_state_dict(torch.load(path, weights_only=True))
    return model


def loss_function(family: str) -> LossFn:
    """Training loss of the family with the common (model, batch, generator) form."""
    if family == "autoregressive":
        return lambda model, x, generator: autoregressive.loss(model, x)
    return diffusion.loss


def token_counts(ids: Tensor) -> np.ndarray:
    """Number of predicted tokens of each sequence: its tokens plus the end token."""
    return (ids != PAD_ID).sum(dim=1).numpy()
