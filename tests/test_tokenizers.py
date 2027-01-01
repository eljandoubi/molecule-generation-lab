import pytest

from molecule_generation.tokenizers import (
    BOS_ID,
    EOS_ID,
    MASK_ID,
    PAD_ID,
    Vocabulary,
    selfies_tokens,
    smiles_tokens,
)


def test_smiles_tokens_keep_two_letter_atoms_and_bracket_atoms_whole():
    assert smiles_tokens("C[C@@H](F)Cl") == ["C", "[C@@H]", "(", "F", ")", "Cl"]
    assert smiles_tokens("c1ccccc1Br") == list("c1ccccc1") + ["Br"]


def test_smiles_tokens_split_bonds_and_double_bond_marks():
    assert smiles_tokens("F/C=C/F") == ["F", "/", "C", "=", "C", "/", "F"]
    assert smiles_tokens("C#N") == ["C", "#", "N"]


def test_smiles_tokens_refuse_a_character_they_cannot_read():
    with pytest.raises(ValueError):
        smiles_tokens("C&C")


def test_smiles_tokens_join_back_to_the_string():
    text = "CC(C)(C)c1ccc2occ(CC(=O)Nc3ccccc3F)c2c1"
    assert "".join(smiles_tokens(text)) == text


def test_selfies_tokens_split_on_brackets():
    assert selfies_tokens("[C][=Branch1][C][O]") == ["[C]", "[=Branch1]", "[C]", "[O]"]


def test_special_ids_are_fixed():
    vocab = Vocabulary(["C", "O"])
    assert [vocab.itos[i] for i in (PAD_ID, BOS_ID, EOS_ID, MASK_ID)] == [
        "<pad>",
        "<bos>",
        "<eos>",
        "<mask>",
    ]
    assert vocab.itos[4:] == ["C", "O"]
    assert len(vocab) == 6


def test_vocabulary_ignores_special_tokens_given_as_ordinary_ones():
    assert len(Vocabulary(["<pad>", "C"])) == 5


def test_encode_adds_the_end_token_then_pads():
    vocab = Vocabulary(["C", "O"])
    assert vocab.encode(["C", "O"], 5) == [4, 5, EOS_ID, PAD_ID, PAD_ID]


def test_encode_fits_exactly_when_tokens_plus_end_equal_length():
    vocab = Vocabulary(["C", "O"])
    assert vocab.encode(["C", "O"], 3) == [4, 5, EOS_ID]
    with pytest.raises(ValueError):
        vocab.encode(["C", "O"], 2)


def test_decode_stops_at_the_first_end_or_padding_token():
    vocab = Vocabulary(["C", "O"])
    assert vocab.decode([4, 5, EOS_ID, 4, PAD_ID]) == ["C", "O"]
    assert vocab.decode([4, PAD_ID, 5]) == ["C"]
    assert vocab.decode([4, 5]) == ["C", "O"]


def test_covers_reports_unseen_tokens():
    vocab = Vocabulary(["C", "O"])
    assert vocab.covers(["C", "O", "C"])
    assert not vocab.covers(["C", "N"])
