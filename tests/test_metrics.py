import numpy as np
import pytest

from molecule_generation.chem import crippen_logp, morgan_bits, parse_molecule
from molecule_generation.metrics import (
    Reference,
    build_reference,
    internal_diversity,
    novelty,
    sample_metrics,
    scaffold_novelty,
    tanimoto_matrix,
    to_canonical,
    unique_at,
    wasserstein_1,
)


def test_canonical_form_of_strings_in_both_representations():
    assert to_canonical("smiles", "OCC") == "CCO"
    assert to_canonical("smiles", "C1CC") is None
    assert to_canonical("smiles", "") is None
    assert to_canonical("selfies", "[C][C][O]") == "CCO"
    assert to_canonical("selfies", "") is None
    assert to_canonical("selfies", "[Ring1][Branch1]") is None
    assert to_canonical("selfies", "[Xx]") is None


def test_unique_at_uses_only_the_first_k_valid_strings():
    valid = ["a", "a", "b", "c"]
    assert unique_at(valid, k=3) == pytest.approx(2 / 3)
    assert unique_at(valid) == pytest.approx(3 / 4)
    assert unique_at([]) is None


def test_novelty_is_computed_on_the_set_of_distinct_molecules():
    # Distinct {a, b, c}, training {a}: two of three are new.
    assert novelty(["a", "b", "b", "c"], {"a"}) == pytest.approx(2 / 3)
    assert novelty([], {"a"}) is None


def test_tanimoto_and_diversity_match_a_hand_calculation():
    bits = np.array([[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]])
    third = 1 / 3  # one shared bit over three set bits in the union
    expected = np.array([[1, third, 0], [third, 1, 0], [0, 0, 1]])
    assert tanimoto_matrix(bits) == pytest.approx(expected)
    # The empty row against itself is 0 / 0 and counts as 1, as in the MOSES code.
    # Mean over the nine ordered pairs is (3 + 2 / 3) / 9 = 11 / 27.
    assert internal_diversity(bits) == pytest.approx(16 / 27)


def test_identical_molecules_have_no_diversity_and_disjoint_ones_have_full():
    same = np.array([[1, 0, 1, 1]] * 4)
    assert internal_diversity(same) == pytest.approx(0.0)
    disjoint = np.eye(4, dtype=int)
    # Diagonal 1, off-diagonal 0: mean 4 / 16.
    assert internal_diversity(disjoint) == pytest.approx(0.75)


def test_wasserstein_of_a_shifted_sample_is_the_shift():
    shifted = wasserstein_1(np.array([0.0, 1.0, 3.0]), np.array([5.0, 6.0, 8.0]))
    assert shifted == pytest.approx(5.0)
    # Different sizes, same distribution: an equal share at 0 and at 1.
    same = wasserstein_1(np.array([0.0, 1.0]), np.array([0, 0, 1, 1.0]))
    assert same == pytest.approx(0.0, abs=1e-12)
    assert wasserstein_1(np.array([]), np.array([1.0])) is None


def test_scaffold_novelty_on_a_hand_made_set():
    # Scaffolds: toluene gives benzene, 3-methylpyridine gives pyridine,
    # cyclohexanol gives cyclohexane, ethane has none. Training has benzene only.
    generated = [
        parse_molecule(s) for s in ("Cc1ccccc1", "Cc1cccnc1", "OC1CCCCC1", "CC")
    ]
    assert scaffold_novelty(generated, {"c1ccccc1"}) == pytest.approx(2 / 3)
    assert scaffold_novelty([parse_molecule("CC")], {"c1ccccc1"}) is None


def test_reference_holds_training_sets_and_test_properties():
    reference = build_reference(["CCO", "Cc1ccccc1", "CCN"], ["c1ccccc1", "CCO"])
    assert reference.train_smiles == {"CCO", "Cc1ccccc1", "CCN"}
    assert reference.train_scaffolds == {"c1ccccc1"}
    assert reference.test_logp.shape == (2,) and reference.test_qed.shape == (2,)
    assert reference.test_logp[0] == pytest.approx(
        crippen_logp(parse_molecule("c1ccccc1"))
    )


def _reference(train, shift):
    mols = [parse_molecule(s) for s in ("CCO", "CCO", "c1ccccc1", "CCN")]
    logp = np.array([crippen_logp(m) for m in mols]) + shift
    return Reference(frozenset(train), frozenset(), logp, np.zeros(4))


def test_sample_metrics_on_a_hand_made_list():
    # Valid: CCO twice, benzene, CCN; invalid: an open ring and an open branch.
    texts = ["CCO", "OCC", "c1ccccc1", "C1CC", "CC(", "CCN"]
    result = sample_metrics(texts, "smiles", _reference({"CCO"}, shift=2.0))
    assert result["samples"] == 6 and result["valid"] == 4
    assert result["validity"] == pytest.approx(4 / 6)
    assert result["distinct"] == 3 and result["distinct_new"] == 2
    assert result["uniqueness"] == pytest.approx(3 / 4)
    assert result["novelty"] == pytest.approx(2 / 3)
    assert result["valid_distinct_new"] == pytest.approx(2 / 6)
    # The generated logP values (with the repeat of ethanol) are the reference
    # shifted down by 2, so the distance is exactly the shift.
    assert result["w1_logp"] == pytest.approx(2.0)
    bits = np.array(
        [morgan_bits(parse_molecule(s)) for s in ("CCN", "CCO", "c1ccccc1")]
    )
    assert result["internal_diversity"] == pytest.approx(internal_diversity(bits))
    assert 0 < result["internal_diversity"] < 1
    assert result["scaffold_novelty"] == pytest.approx(1.0)


def test_sample_metrics_without_any_valid_string():
    result = sample_metrics(["C1CC", "CC("], "smiles", _reference(set(), shift=0.0))
    assert result["validity"] == 0.0 and result["valid"] == 0
    for key in ("uniqueness", "novelty", "internal_diversity", "w1_logp", "w1_qed"):
        assert result[key] is None
    assert result["valid_distinct_new"] == 0.0


def test_sample_metrics_reads_selfies_through_the_decoder():
    result = sample_metrics(
        ["[C][C][O]", "[C][C][N]", "[Ring1][Branch1]"],
        "selfies",
        _reference(set(), shift=0.0),
    )
    assert result["valid"] == 2 and result["distinct"] == 2
    assert result["validity"] == pytest.approx(2 / 3)
