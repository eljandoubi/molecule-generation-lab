from rdkit import Chem

from molecule_generation.chem import (
    canonical_smiles,
    morgan_bits,
    murcko_scaffold,
    parse_molecule,
    selfies_to_smiles,
    smiles_to_selfies,
)


def test_parse_molecule_rejects_empty_and_broken_strings():
    assert parse_molecule("") is None
    assert parse_molecule("C(") is None
    assert parse_molecule("C1CC") is None


def test_parse_molecule_needs_at_least_one_atom(monkeypatch):
    # RDKit accepts the empty string as a zero-atom molecule; it is not valid here.
    # It is the only zero-atom case found: a space, a dot, brackets and a lone
    # hydrogen either fail to parse or keep their atom, so the count is a guard.
    assert Chem.MolFromSmiles("").GetNumAtoms() == 0
    assert parse_molecule("") is None
    for text in (" ", ".", "[]", "()"):
        assert Chem.MolFromSmiles(text) is None
        assert parse_molecule(text) is None
    assert Chem.MolFromSmiles("[H][H]").GetNumAtoms() == 2
    assert parse_molecule("CC").GetNumAtoms() == 2
    # The guard on a non-empty string, which no reachable input reaches: a parser
    # that returns a molecule without atoms.
    monkeypatch.setattr(Chem, "MolFromSmiles", lambda text: Chem.Mol())
    assert parse_molecule("CC") is None


def test_parse_molecule_rejects_a_valence_violation():
    # Pentavalent carbon: the string is well formed but chemically impossible.
    assert parse_molecule("C(C)(C)(C)(C)C") is None


def test_canonical_smiles_is_one_string_per_molecule():
    assert canonical_smiles("OCC") == canonical_smiles("CCO") == "CCO"
    assert canonical_smiles("C1=CC=CC=C1") == "c1ccccc1"
    assert canonical_smiles("not a molecule") is None


def test_selfies_round_trip_of_ethanol():
    # Each atom is one symbol, single bonds are implicit: C, C, O.
    assert smiles_to_selfies("CCO") == "[C][C][O]"
    assert selfies_to_smiles("[C][C][O]") == "CCO"


def test_selfies_with_an_unknown_symbol_is_refused():
    assert selfies_to_smiles("[C][XYZ][O]") is None


def test_a_selfies_string_of_only_a_ring_symbol_decodes_to_no_atom():
    assert selfies_to_smiles("[Ring1][Branch1]") == ""


def test_murcko_scaffold_drops_side_chains_and_keeps_linkers():
    toluene = Chem.MolFromSmiles("Cc1ccccc1")
    assert murcko_scaffold(toluene) == "c1ccccc1"
    bibenzyl = Chem.MolFromSmiles("c1ccccc1CCc1ccccc1")
    expected = Chem.MolToSmiles(Chem.MolFromSmiles("c1ccc(CCc2ccccc2)cc1"))
    assert murcko_scaffold(bibenzyl) == expected


def test_murcko_scaffold_of_a_molecule_without_ring_is_none():
    assert murcko_scaffold(Chem.MolFromSmiles("CCO")) is None


def test_scaffold_ignores_stereo_marks():
    left = Chem.MolFromSmiles("C[C@H](N)c1ccccc1")
    right = Chem.MolFromSmiles("C[C@@H](N)c1ccccc1")
    assert murcko_scaffold(left) == murcko_scaffold(right) == "c1ccccc1"


def test_morgan_bits_is_a_1024_long_binary_array():
    bits = morgan_bits(Chem.MolFromSmiles("CC(=O)Nc1ccccc1"))
    assert bits.shape == (1024,)
    assert set(bits.tolist()) <= {0, 1}
    assert bits.sum() > 0


def test_morgan_bits_is_the_same_for_the_same_molecule():
    one = morgan_bits(Chem.MolFromSmiles("OCC"))
    two = morgan_bits(Chem.MolFromSmiles("CCO"))
    assert (one == two).all()
