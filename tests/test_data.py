import numpy as np
import pytest

import molecule_generation.data as data
from molecule_generation.data import (
    Entry,
    build_vocabulary,
    draw_subset,
    encode_entries,
    process_row,
    read_subset,
    subset_order,
    write_subset,
)
from molecule_generation.tokenizers import EOS_ID, PAD_ID, smiles_tokens, tokenize

# Rows in processing order, with what each one must become (cap 5, sizes 2, 1, 1):
RAW = [
    "C(",  # 0 does not parse: failed
    "CCCCCC",  # 1 six tokens, one over the cap: long in both representations
    "CCO",  # 2 first training molecule
    "OCC",  # 3 same molecule as row 2: duplicate
    "CC",  # 4 second training molecule, the training set is now full
    "CCN",  # 5 N never occurs in the training molecules: unseen token
    "CCCCC",  # 6 exactly five tokens, at the cap: validation
    "CCC",  # 7 test
    "C",  # 8 never processed, the test set is full
]


def test_process_row_gives_canonical_smiles_and_selfies():
    assert process_row("OCC") == Entry("CCO", "[C][C][O]")


def test_process_row_refuses_an_unparsable_row():
    assert process_row("C(") is None


def test_process_row_refuses_a_row_whose_selfies_does_not_round_trip(monkeypatch):
    monkeypatch.setattr(data, "selfies_to_smiles", lambda text: "C")
    assert process_row("CCO") is None


def test_draw_subset_follows_the_order_and_counts_each_reason():
    subset = draw_subset(RAW, range(len(RAW)), (2, 1, 1), cap=5)
    assert [e.smiles for e in subset.train] == ["CCO", "CC"]
    assert [e.smiles for e in subset.val] == ["CCCCC"]
    assert [e.smiles for e in subset.test] == ["CCC"]
    assert subset.stats == {
        "processed": 8,
        "failed": 1,
        "long_smiles": 1,
        "long_selfies": 1,
        "long_union": 1,
        "duplicate": 1,
        "unseen_token": 1,
        "kept": 4,
    }


def test_every_processed_row_has_exactly_one_outcome():
    chains = ["C" * k for k in range(1, 31)]
    order = subset_order(len(chains), seed=3)
    subset = draw_subset(chains, order, (5, 3, 3), cap=20)
    s = subset.stats
    outcomes = s["failed"] + s["long_union"] + s["duplicate"] + s["unseen_token"]
    assert s["processed"] == outcomes + s["kept"]
    assert s["long_union"] >= max(s["long_smiles"], s["long_selfies"])
    parts = [e.smiles for part in (subset.train, subset.val, subset.test) for e in part]
    assert len(parts) == len(set(parts)) == 11
    assert all(len(smiles_tokens(smiles)) <= 20 for smiles in parts)


def test_validation_and_test_tokens_are_all_in_the_training_vocabulary():
    raw = ["C" * k for k in range(1, 12)] + ["C" * k + "O" for k in range(1, 12)]
    subset = draw_subset(raw, subset_order(len(raw), 1), (6, 3, 3), cap=20)
    for representation in ("smiles", "selfies"):
        vocab = build_vocabulary(subset.train, representation)
        for entry in subset.val + subset.test:
            assert vocab.covers(
                tokenize(representation, getattr(entry, representation))
            )


def test_subset_order_is_a_permutation_fixed_by_the_seed():
    one = subset_order(50, seed=7)
    assert sorted(one.tolist()) == list(range(50))
    assert (one == subset_order(50, seed=7)).all()
    assert not (one == subset_order(50, seed=8)).all()


def test_progress_callback_reports_every_five_thousand_rows():
    calls = []
    raw = ["CC"] * 5000 + ["CCC"]
    draw_subset(
        raw,
        range(len(raw)),
        (1, 1, 1),
        cap=5,
        on_progress=lambda n, k: calls.append((n, k)),
    )
    assert calls == [(5000, 1)]


def test_write_then_read_gives_the_same_molecules(tmp_path):
    subset = draw_subset(RAW, range(len(RAW)), (2, 1, 1), cap=5)
    path = tmp_path / "subset.csv"
    write_subset(subset, path)
    again = read_subset(path)
    assert again.train == subset.train
    assert again.val == subset.val
    assert again.test == subset.test


def test_encode_entries_pads_to_the_length():
    entries = [Entry("CCO", "[C][C][O]")]
    vocab = build_vocabulary(entries, "smiles")
    # Vocabulary order is the four special tokens, then C (id 4) and O (id 5).
    ids = encode_entries(entries, "smiles", vocab, length=6)
    assert ids.tolist() == [[4, 4, 5, EOS_ID, PAD_ID, PAD_ID]]
    assert ids.dtype == np.int64


def test_encode_entries_refuses_a_molecule_longer_than_the_length():
    entries = [Entry("CCO", "[C][C][O]")]
    vocab = build_vocabulary(entries, "selfies")
    with pytest.raises(ValueError):
        encode_entries(entries, "selfies", vocab, length=3)
