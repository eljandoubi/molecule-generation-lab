import math

import torch
from torch import nn

from molecule_generation import autoregressive as ar
from molecule_generation.tokenizers import BOS_ID, EOS_ID, MASK_ID, PAD_ID

VOCAB = 7  # four special tokens, then the symbols 4, 5 and 6


class Fixed(nn.Module):
    """Returns the same logits at every position."""

    def __init__(self, logits):
        super().__init__()
        self.logits = torch.tensor(logits, dtype=torch.float32)

    def forward(self, ids):
        return self.logits.expand(*ids.shape, VOCAB)

    def step(self, ids, past, start):
        return self.forward(ids), past


def test_log_probs_give_no_mass_to_pad_start_and_mask():
    probs = ar.log_probs(torch.zeros(2, 3, VOCAB)).exp()
    assert torch.allclose(probs.sum(-1), torch.ones(2, 3))
    assert probs[..., [PAD_ID, BOS_ID, MASK_ID]].sum() == 0
    # Four tokens remain, the end token and three symbols: each has probability 1/4.
    assert torch.allclose(probs[..., EOS_ID], torch.full((2, 3), 0.25))


def test_uniform_model_costs_ln_four_per_predicted_token():
    model = Fixed([0.0] * VOCAB)
    x = torch.tensor([[4, 5, 4, EOS_ID, PAD_ID, PAD_ID], [4, EOS_ID] + [PAD_ID] * 4])
    nll = ar.sequence_nll(model, x)
    # Three symbols and the end token are predicted in the first row, one and the end
    # token in the second. Padding is not predicted.
    assert torch.allclose(nll, torch.tensor([4 * math.log(4), 2 * math.log(4)]))


def test_nll_of_a_model_that_prefers_symbol_four():
    # Weights over the end token and the symbols 4, 5, 6 are 1, 3, 1, 1 (sum 6).
    model = Fixed([0.0, 0.0, 0.0, 0.0, math.log(3), 0.0, 0.0])
    x = torch.tensor([[4, 5, EOS_ID, PAD_ID]])
    expected = math.log(2) + 2 * math.log(6)  # -ln(1/2) - ln(1/6) - ln(1/6)
    assert math.isclose(ar.sequence_nll(model, x).item(), expected, rel_tol=1e-6)


def test_loss_is_the_mean_over_predicted_tokens_of_the_batch():
    model = Fixed([0.0] * VOCAB)
    x = torch.tensor([[4, 5, 4, EOS_ID, PAD_ID, PAD_ID], [4, EOS_ID] + [PAD_ID] * 4])
    assert math.isclose(ar.loss(model, x).item(), math.log(4), rel_tol=1e-6)


def test_shift_right_puts_the_start_token_first_and_drops_the_last_token():
    x = torch.tensor([[4, 5, EOS_ID, PAD_ID]])
    assert ar.shift_right(x).tolist() == [[BOS_ID, 4, 5, EOS_ID]]


class Scripted(nn.Module):
    """Emits symbol 4 at positions 0 to 2 and the end token at position 3."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def step(self, ids, past, start):
        self.calls += 1
        logits = torch.zeros(ids.shape[0], 1, VOCAB)
        logits[:, :, 4 if start < 3 else EOS_ID] = 50.0
        return logits, past


def test_sample_stops_when_every_row_has_ended_and_pads_the_rest():
    model = Scripted()
    out = ar.sample(model, 5, 8, 1.0, torch.Generator().manual_seed(0))
    assert out.tolist() == [[4, 4, 4, EOS_ID] + [PAD_ID] * 4] * 5
    assert model.calls == 4


def test_temperature_divides_the_logits():
    # Weights over the end token and the symbols 4, 5, 6 are 1, 2, 1, 1.
    model = Fixed([0.0, 0.0, 0.0, 0.0, math.log(2), 0.0, 0.0])
    for temperature, expected in ((1.0, 2 / 5), (0.5, 4 / 7)):
        g = torch.Generator().manual_seed(1)
        first = ar.sample(model, 20_000, 1, temperature, g)[:, 0]
        share = (first == 4).float().mean().item()
        assert abs(share - expected) < 0.015
