import selfies as sf

from molecule_generation.robustness import classify, count_outcomes, random_strings


def test_random_strings_repeat_and_stay_in_range():
    alphabet = ["[C]", "[O]", "[N]"]
    a = random_strings(alphabet, 200, 5, 40, seed=1)
    assert a == random_strings(alphabet, 200, 5, 40, seed=1)
    assert a != random_strings(alphabet, 200, 5, 40, seed=2)
    tokens = [list(sf.split_selfies(s)) for s in a]
    assert {len(t) for t in tokens} <= set(range(5, 41))
    assert min(len(t) for t in tokens) == 5 and max(len(t) for t in tokens) == 40
    assert all(set(t) <= set(alphabet) for t in tokens)


def test_tokens_are_drawn_uniformly_from_the_alphabet():
    alphabet = ["[C]", "[O]", "[N]", "[F]"]
    text = "".join(random_strings(alphabet, 2000, 10, 10, seed=0))
    tokens = list(sf.split_selfies(text))
    assert len(tokens) == 20_000
    for token in alphabet:
        # Each of 4 tokens has probability 1/4: 5000 +- 4 * sqrt(20000 * 3 / 16).
        assert abs(tokens.count(token) - 5000) < 4 * (20_000 * 3 / 16) ** 0.5


def test_each_selfies_outcome_on_a_hand_made_string():
    assert classify("selfies", "[C][C][O]") == "valid"
    assert classify("selfies", "[Ring1][Branch1]") == "empty"
    assert classify("selfies", "[Xx]") == "decoder_error"
    assert classify("selfies", "") == "empty"


def test_each_smiles_outcome_on_a_hand_made_string():
    assert classify("smiles", "CCO") == "valid"
    assert classify("smiles", "C1CC") == "rdkit_failure"
    assert classify("smiles", "CC(") == "rdkit_failure"
    assert classify("smiles", "") == "empty"


def test_count_outcomes_sums_to_the_number_of_strings():
    counts = count_outcomes("smiles", ["CCO", "OCC", "C(", "", "c1ccccc1"])
    assert counts == {
        "strings": 5,
        "valid": 3,
        "decoder_error": 0,
        "empty": 1,
        "rdkit_failure": 1,
    }


def test_random_selfies_strings_are_all_valid_for_a_real_alphabet():
    alphabet = (
        "[C] [=C] [#C] [N] [=N] [#N] [O] [=O] [F] [Cl] [S] [Branch1] [Branch2] "
        "[Ring1] [Ring2] [=Branch1] [C@H1] [C@@H1] [NH1] [N+1] [O-1]"
    ).split()
    strings = random_strings(alphabet, 1000, 5, 40, seed=3)
    counts = count_outcomes("selfies", strings)
    assert counts["valid"] + counts["empty"] == 1000
    assert counts["decoder_error"] == 0 and counts["rdkit_failure"] == 0
