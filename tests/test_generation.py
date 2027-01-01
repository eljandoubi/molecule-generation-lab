import pytest
import torch
from torch import nn

from molecule_generation import autoregressive
from molecule_generation.generation import (
    autoregressive_calls,
    draw_samples,
    nll_draws,
    strings_of,
    summarize_draws,
)
from molecule_generation.models import Transformer
from molecule_generation.tokenizers import Vocabulary

LENGTH = 7


def _model(family: str) -> Transformer:
    torch.manual_seed(0)
    return Transformer(
        9,
        LENGTH,
        causal=family == "autoregressive",
        d_model=16,
        n_layers=1,
        n_heads=2,
        d_ff=32,
    )


def _data() -> torch.Tensor:
    rows = [[4, 5, 6, 2, 0, 0, 0], [5, 8, 7, 6, 2, 0, 0]]
    return torch.tensor([rows[i % 2] for i in range(8)])


@pytest.mark.parametrize("family", ["autoregressive", "diffusion"])
def test_first_samples_do_not_depend_on_how_many_are_asked_for(family):
    model = _model(family)
    kwargs = {"steps": 4, "temperature": 1.0, "seed": 7, "chunk": 2}
    short = draw_samples(family, model, 4, LENGTH, **kwargs)
    long = draw_samples(family, model, 6, LENGTH, **kwargs)
    assert short.shape == (4, LENGTH) and long.shape == (6, LENGTH)
    assert torch.equal(short, long[:4])


@pytest.mark.parametrize("family", ["autoregressive", "diffusion"])
def test_samples_repeat_for_a_seed_and_change_with_it(family):
    model = _model(family)
    kwargs = {"steps": 4, "temperature": 1.0, "chunk": 4}
    a = draw_samples(family, model, 8, LENGTH, seed=1, **kwargs)
    assert torch.equal(a, draw_samples(family, model, 8, LENGTH, seed=1, **kwargs))
    assert not torch.equal(a, draw_samples(family, model, 8, LENGTH, seed=2, **kwargs))


def test_diffusion_samples_never_contain_the_mask_or_start_token():
    samples = draw_samples(
        "diffusion", _model("diffusion"), 64, LENGTH, steps=4, temperature=1.0, seed=0
    )
    assert not ((samples == 1) | (samples == 3)).any()


def test_autoregressive_nll_is_exact_and_ignores_seed_and_chunk():
    model = _model("autoregressive")
    x = _data()
    a = nll_draws("autoregressive", model, x, draws=5, seed=0, chunk=3)
    b = nll_draws("autoregressive", model, x, draws=1, seed=9, chunk=8)
    assert a.shape == (1, 8)
    assert torch.allclose(a, b, atol=1e-5)
    assert torch.allclose(a[0], autoregressive.sequence_nll(model, x), atol=1e-5)


def test_diffusion_bound_draws_have_the_requested_shape_and_repeat():
    model = _model("diffusion")
    x = _data()
    a = nll_draws("diffusion", model, x, draws=3, seed=4, chunk=4)
    assert a.shape == (3, 8)
    assert torch.equal(a, nll_draws("diffusion", model, x, draws=3, seed=4, chunk=4))
    assert not torch.equal(a[0], a[1])


def test_summary_of_draws_matches_a_hand_calculation():
    # Molecule 0 has draws 1 and 3 (variance 2), molecule 1 has 2 and 4 (variance 2).
    # The average of the two means has variance (1 / 2**2) * (2 / 2 + 2 / 2) = 0.5.
    estimates = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    mean, standard_error = summarize_draws(estimates)
    assert mean.tolist() == [2.0, 3.0]
    assert standard_error == pytest.approx(0.5**0.5)


def test_summary_of_a_single_exact_row_has_no_error():
    mean, standard_error = summarize_draws(torch.tensor([[1.0, 2.0]]))
    assert mean.tolist() == [1.0, 2.0] and standard_error == 0.0


def test_call_count_of_a_chunk_is_the_length_of_its_longest_sequence():
    # Chunks of two: four positions then three, counting the end token.
    samples = torch.tensor([[4, 2, 0, 0], [4, 5, 6, 2], [4, 4, 2, 0], [4, 2, 0, 0]])
    assert autoregressive_calls(samples, chunk=2) == [4, 3]
    assert autoregressive_calls(samples, chunk=4) == [4]


class Counting(nn.Module):
    """A model that counts the steps the sampler asks it for."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.calls = 0

    def step(self, ids, past=None, start=0):
        self.calls += 1
        return self.model.step(ids, past, start)


def test_the_counted_calls_are_the_calls_the_sampler_makes():
    model = Counting(_model("autoregressive"))
    samples = draw_samples(
        "autoregressive",
        model,
        6,
        LENGTH,
        steps=None,
        temperature=1.0,
        seed=3,
        chunk=2,
    )
    counts = autoregressive_calls(samples, chunk=2)
    assert len(counts) == 3 and max(counts) <= LENGTH
    assert sum(counts) == model.calls


def test_strings_of_stop_at_the_first_end_or_padding_token():
    vocab = Vocabulary(["C", "O", "N"])  # ids: C 4, N 5, O 6 after the four specials
    samples = torch.tensor([[4, 6, 2, 0], [4, 5, 0, 6], [2, 4, 4, 4], [4, 4, 4, 4]])
    assert strings_of(samples, vocab) == ["CO", "CN", "", "CCCC"]
