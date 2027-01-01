"""Metrics of the MOSES paper for a set of generated strings."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from rdkit.Chem import Mol
from scipy.stats import wasserstein_distance

from molecule_generation.chem import (
    canonical_smiles,
    crippen_logp,
    morgan_bits,
    murcko_scaffold,
    parse_molecule,
    qed_score,
    selfies_to_smiles,
)

UNIQUE_K = 10_000


@dataclass(frozen=True)
class Reference:
    """What generated molecules are compared with."""

    train_smiles: frozenset[str]
    train_scaffolds: frozenset[str]
    test_logp: np.ndarray
    test_qed: np.ndarray


def to_canonical(representation: str, text: str) -> str | None:
    """Canonical SMILES of a generated string, None when it is not a molecule."""
    smiles = text if representation == "smiles" else selfies_to_smiles(text)
    return None if smiles is None else canonical_smiles(smiles)


def scaffolds_of(mols: Iterable[Mol]) -> set[str]:
    """Bemis-Murcko scaffolds of the molecules that have at least one ring."""
    found = {murcko_scaffold(m) for m in mols}
    found.discard(None)
    return found


def build_reference(train: Sequence[str], test: Sequence[str]) -> Reference:
    """Reference from canonical SMILES of the training and test molecules."""
    test_mols = [parse_molecule(s) for s in test]
    return Reference(
        frozenset(train),
        frozenset(scaffolds_of(parse_molecule(s) for s in set(train))),
        np.array([crippen_logp(m) for m in test_mols]),
        np.array([qed_score(m) for m in test_mols]),
    )


def unique_at(valid: Sequence[str], k: int = UNIQUE_K) -> float | None:
    """Share of distinct strings among the first k valid ones (unique@K)."""
    head = valid[:k]
    return len(set(head)) / len(head) if head else None


def novelty(distinct: Collection[str], train: Collection[str]) -> float | None:
    """Share of the distinct valid molecules that are not in the training set."""
    items = set(distinct)
    return len(items - set(train)) / len(items) if items else None


def tanimoto_matrix(bits: np.ndarray) -> np.ndarray:
    """Pairwise Tanimoto similarity of 0 or 1 rows, with 0 / 0 counted as 1."""
    x = bits.astype(np.float64)
    shared = x @ x.T
    size = x.sum(axis=1)
    union = size[:, None] + size[None, :] - shared
    with np.errstate(invalid="ignore", divide="ignore"):
        similarity = shared / union
    similarity[np.isnan(similarity)] = 1.0
    return similarity


def internal_diversity(bits: np.ndarray) -> float:
    """IntDiv_1 of MOSES, one minus the mean Tanimoto over all ordered pairs."""
    return 1.0 - float(tanimoto_matrix(bits).mean())


def wasserstein_1(generated: np.ndarray, reference: np.ndarray) -> float | None:
    """Wasserstein-1 distance between two samples of a property."""
    if len(generated) == 0:
        return None
    return float(wasserstein_distance(generated, reference))


def scaffold_novelty(
    mols: Iterable[Mol], train_scaffolds: Collection[str]
) -> float | None:
    """Share of the distinct generated scaffolds that no training molecule has."""
    found = scaffolds_of(mols)
    return len(found - set(train_scaffolds)) / len(found) if found else None


def sample_metrics(
    texts: Sequence[str],
    representation: str,
    reference: Reference,
    *,
    diversity_n: int = 2000,
    seed: int = 0,
) -> dict:
    """Validity, uniqueness, novelty, diversity, property distances and scaffolds."""
    canonical = [to_canonical(representation, t) for t in texts]
    valid = [c for c in canonical if c is not None]
    counts = Counter(valid)
    distinct = sorted(counts)
    fresh = [s for s in distinct if s not in reference.train_smiles]
    result = {
        "samples": len(texts),
        "valid": len(valid),
        "distinct": len(distinct),
        "distinct_new": len(fresh),
        "validity": len(valid) / len(texts),
        "uniqueness": unique_at(valid),
        "novelty": novelty(distinct, reference.train_smiles),
        "valid_distinct_new": len(fresh) / len(texts),
    }
    mols = [parse_molecule(s) for s in distinct]
    repeats = [counts[s] for s in distinct]
    logp = np.repeat([crippen_logp(m) for m in mols], repeats)
    qed = np.repeat([qed_score(m) for m in mols], repeats)
    chosen = np.random.default_rng(seed).permutation(len(mols))[:diversity_n]
    bits = np.array([morgan_bits(mols[i]) for i in chosen])
    result.update(
        {
            "internal_diversity": internal_diversity(bits) if len(bits) else None,
            "w1_logp": wasserstein_1(logp, reference.test_logp),
            "w1_qed": wasserstein_1(qed, reference.test_qed),
            "scaffold_novelty": scaffold_novelty(mols, reference.train_scaffolds),
        }
    )
    return result
