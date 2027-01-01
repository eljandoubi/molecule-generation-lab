import numpy as np
import torch
from torch import nn

from molecule_generation.data import Subset, process_row, write_subset
from molecule_generation.experiment import (
    CONFIGS,
    LENGTH,
    build_model,
    config_name,
    load_corpus,
    load_model,
    loss_function,
    token_counts,
)
from molecule_generation.models import count_parameters
from molecule_generation.train import batch_indices, fit

SMILES = ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "CCC", "CCCC", "C1CC1", "CCCO"]


def _write_subset(path):
    entries = [process_row(s) for s in SMILES]
    subset = Subset(entries[:6], entries[6:7], entries[7:], {})
    write_subset(subset, path)


def test_config_names_cover_the_four_configurations():
    names = [config_name(r, f) for r, f in CONFIGS]
    assert names == ["smiles-ar", "smiles-diffusion", "selfies-ar", "selfies-diffusion"]


def test_corpus_has_padded_tensors_and_vocabularies_of_the_training_tokens(tmp_path):
    _write_subset(tmp_path / "subset.csv")
    corpus = load_corpus(tmp_path / "subset.csv")
    assert LENGTH == 57
    assert corpus.tensor("smiles", "train").shape == (6, LENGTH)
    assert corpus.tensor("selfies", "val").shape == (1, LENGTH)
    assert corpus.tensor("smiles", "test").shape == (1, LENGTH)
    # Four specials plus C, c, O, N, (, ), =, 1 for SMILES.
    assert len(corpus.vocabs["smiles"]) == 4 + 8
    assert int(corpus.tensor("smiles", "train").max()) < len(corpus.vocabs["smiles"])


def test_token_counts_include_the_end_token():
    ids = torch.tensor([[4, 5, 2, 0, 0], [4, 2, 0, 0, 0]])
    assert token_counts(ids).tolist() == [3, 2]


def test_the_two_representations_of_a_seed_train_on_the_same_rows(tmp_path):
    _write_subset(tmp_path / "subset.csv")
    corpus = load_corpus(tmp_path / "subset.csv")
    smiles = corpus.tensor("smiles", "train")
    selfies = corpus.tensor("selfies", "train")
    assert len(smiles) == len(selfies) == len(corpus.subset.train)
    orders = [batch_indices(len(ids), 2, 5, seed=1) for ids in (smiles, selfies)]
    assert np.array_equal(orders[0], orders[1])
    for row in orders[0].ravel().tolist():
        entry = corpus.subset.train[row]
        smiles_tokens = corpus.vocabs["smiles"].decode(smiles[row].tolist())
        selfies_tokens = corpus.vocabs["selfies"].decode(selfies[row].tolist())
        assert "".join(smiles_tokens) == entry.smiles
        assert "".join(selfies_tokens) == entry.selfies


def _rows_seen_by_a_run(corpus, representation, steps, batch_size, seed):
    """The row numbers the training loop feeds to the loss, step by step."""
    data = corpus.tensor(representation, "train")
    numbers = {tuple(row.tolist()): i for i, row in enumerate(data)}
    assert len(numbers) == len(data)
    seen = []

    def record(model, batch, generator):
        seen.append([numbers[tuple(row.tolist())] for row in batch])
        return model(batch).sum()

    model = nn.Embedding(int(data.max()) + 1, 2)
    fit(
        model,
        record,
        data,
        steps=steps,
        batch_size=batch_size,
        seed=seed,
        peak_lr=1e-3,
    )
    return seen


def test_a_run_of_a_seed_trains_on_the_same_molecules_in_both_representations(tmp_path):
    _write_subset(tmp_path / "subset.csv")
    corpus = load_corpus(tmp_path / "subset.csv")
    assert not torch.equal(
        corpus.tensor("smiles", "train"), corpus.tensor("selfies", "train")
    )
    seen = [
        _rows_seen_by_a_run(corpus, representation, 4, 2, seed=1)
        for representation in ("smiles", "selfies")
    ]
    assert len(seen[0]) == 4 and all(len(batch) == 2 for batch in seen[0])
    assert seen[0] == seen[1]


def test_both_families_start_from_the_same_weights_for_a_seed():
    a = build_model("autoregressive", 54, seed=2)
    b = build_model("diffusion", 54, seed=2)
    assert a.causal and not b.causal
    assert all(
        torch.equal(x, y)
        for x, y in zip(a.state_dict().values(), b.state_dict().values(), strict=True)
    )
    c = build_model("diffusion", 54, seed=3)
    assert not torch.equal(a.tokens.weight, c.tokens.weight)
    assert count_parameters(a) == count_parameters(c)


def test_loss_functions_take_a_model_a_batch_and_a_generator():
    x = torch.tensor([[4, 5, 2, 0, 0, 0, 0]] * 4)
    for family in ("autoregressive", "diffusion"):
        model = build_model(family, 9, seed=0)
        value = loss_function(family)(model, x, torch.Generator().manual_seed(0))
        assert value.ndim == 0 and torch.isfinite(value)


def test_load_model_restores_the_saved_weights(tmp_path):
    model = build_model("diffusion", 54, seed=4)
    torch.save(model.state_dict(), tmp_path / "weights.pt")
    loaded = load_model("diffusion", 54, seed=99, path=tmp_path / "weights.pt")
    pairs = zip(model.state_dict().values(), loaded.state_dict().values(), strict=True)
    assert all(torch.equal(a, b) for a, b in pairs)
    assert not loaded.causal
