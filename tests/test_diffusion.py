import itertools
import math

import numpy as np
import pytest
import torch
from torch import nn

from molecule_generation import diffusion
from molecule_generation.models import Transformer
from molecule_generation.tokenizers import BOS_ID, MASK_ID

VOCAB = 7  # four special tokens, then the symbols 4, 5 and 6
NEG = -1e9


class OneToken(nn.Module):
    """A sequence of length 1 over three symbols with a known categorical law."""

    def __init__(self, probs):
        super().__init__()
        self.logits = torch.full((VOCAB,), NEG)
        self.logits[4:] = torch.log(torch.tensor(probs))

    def forward(self, z):
        return self.logits.expand(*z.shape, VOCAB)


# Tables over the symbols 4 and 5. Position 1 sees the state of position 2 (mask, 4 or
# 5) and position 2 sees the state of position 1.
Q1 = {MASK_ID: (0.6, 0.4), 4: (0.7, 0.3), 5: (0.2, 0.8)}
Q2 = {MASK_ID: (0.5, 0.5), 4: (0.9, 0.1), 5: (0.3, 0.7)}


class TwoTokens(nn.Module):
    """A sequence of length 2 whose denoiser is given by the two tables above."""

    def forward(self, z):
        logits = torch.full((*z.shape, VOCAB), NEG)
        for state, probs in Q1.items():
            logits[z[:, 1] == state, 0, 4:6] = torch.log(torch.tensor(probs))
        for state, probs in Q2.items():
            logits[z[:, 0] == state, 1, 4:6] = torch.log(torch.tensor(probs))
        return logits


def test_log_probs_remove_the_mask_and_start_tokens():
    probs = diffusion.log_probs(torch.randn(2, 3, VOCAB)).exp()
    assert torch.allclose(probs.sum(-1), torch.ones(2, 3))
    assert probs[..., [BOS_ID, MASK_ID]].sum() == 0


def test_sample_time_follows_a_half_and_half_mixture():
    t, _ = diffusion.sample_time(200_000, torch.Generator().manual_seed(0))
    # Mean: 1/2 * 1/2 (uniform) + 1/2 * 1/3 (Beta(1/2, 1) has mean (1/2) / (3/2)).
    assert abs(t.mean().item() - (0.25 + 1 / 6)) < 0.003
    # P(t < 0.01): 1/2 * 0.01 (uniform) + 1/2 * sqrt(0.01) (Beta(1/2, 1) cdf is sqrt).
    assert abs((t < 0.01).float().mean().item() - (0.005 + 0.05)) < 0.002


def test_sample_time_density_is_that_of_the_mixture():
    t, density = diffusion.sample_time(4, torch.Generator().manual_seed(0))
    assert torch.allclose(density, 0.5 + 0.25 / t.sqrt())
    t, density = diffusion.sample_time(1, torch.Generator().manual_seed(0))
    assert torch.allclose(density, 0.5 / t.sqrt())


def test_masked_nll_of_one_token_is_minus_log_of_its_probability():
    model = OneToken((0.5, 0.3, 0.2))
    x = torch.tensor([[5]])
    assert diffusion.masked_nll(
        model, x, torch.tensor([[True]])
    ).item() == pytest.approx(-math.log(0.3))
    assert diffusion.masked_nll(model, x, torch.tensor([[False]])).item() == 0.0


def test_bound_at_the_optimal_denoiser_is_the_entropy_of_the_law():
    # H = -(0.5 ln 0.5 + 0.3 ln 0.3 + 0.2 ln 0.2)
    #   = 0.5 ln 2 + 0.3 ln(10/3) + 0.2 ln 5 = 0.346574 + 0.361192 + 0.321888.
    entropy = 1.029653
    # With alpha(t) = 1 - t a token is masked with probability t and the weight is
    # -1/t, so at every t the expected loss is (1/t) * t * (-ln p) and its integral
    # over t in (0, 1) is the expected value of -ln p, the entropy.
    probs = torch.tensor([0.5, 0.3, 0.2])
    g = torch.Generator().manual_seed(0)
    x = 4 + torch.multinomial(probs, 200_000, replacement=True, generator=g)[:, None]
    optimal = diffusion.nelbo(OneToken((0.5, 0.3, 0.2)), x, g)
    standard_error = optimal.std().item() / math.sqrt(len(optimal))
    assert abs(optimal.mean().item() - entropy) < 4 * standard_error
    assert standard_error < 0.01
    # A denoiser that ignores the law pays ln 3, the bound of the uniform law, which
    # is larger than the entropy.
    uniform = diffusion.nelbo(OneToken((1 / 3, 1 / 3, 1 / 3)), x, g)
    standard_error = uniform.std().item() / math.sqrt(len(uniform))
    assert abs(uniform.mean().item() - math.log(3)) < 4 * standard_error
    assert uniform.mean() > optimal.mean()


def test_masked_nll_of_two_tokens_matches_the_tables():
    x = torch.tensor([[4, 5]])
    both = torch.tensor([[True, True]])
    first = torch.tensor([[True, False]])
    second = torch.tensor([[False, True]])
    none = torch.tensor([[False, False]])
    model = TwoTokens()
    # Both masked: -ln Q1[mask][4] - ln Q2[mask][5] = -ln 0.6 - ln 0.5.
    assert diffusion.masked_nll(model, x, both).item() == pytest.approx(
        -math.log(0.6) - math.log(0.5)
    )
    # Only position 1 masked, position 2 shows 5: -ln Q1[5][4] = -ln 0.2.
    assert diffusion.masked_nll(model, x, first).item() == pytest.approx(-math.log(0.2))
    # Only position 2 masked, position 1 shows 4: -ln Q2[4][5] = -ln 0.1.
    assert diffusion.masked_nll(model, x, second).item() == pytest.approx(
        -math.log(0.1)
    )
    assert diffusion.masked_nll(model, x, none).item() == 0.0


def test_two_token_bound_is_above_the_exact_likelihood_and_the_estimator_finds_it():
    # Integrating (1/t) * E[masked nll] over t gives, for x = (4, 5),
    #   1/2 * (-ln 0.6 - ln 0.5 - ln 0.2 - ln 0.1) = 2.557998
    # since the patterns "only one masked" weigh (1 - t) and "both masked" weigh t.
    bound = 0.5 * (-math.log(0.6) - math.log(0.5) - math.log(0.2) - math.log(0.1))
    assert bound == pytest.approx(2.557998, abs=1e-6)
    # The model reaches (4, 5) by unmasking position 1 first or position 2 first,
    # each with probability 1/2: p = 1/2 * 0.6 * 0.1 + 1/2 * 0.5 * 0.2 = 0.08.
    exact_nll = -math.log(0.08)
    assert exact_nll == pytest.approx(2.525729, abs=1e-6)
    assert bound > exact_nll
    g = torch.Generator().manual_seed(2)
    x = torch.tensor([[4, 5]]).repeat(300_000, 1)
    estimates = diffusion.nelbo(TwoTokens(), x, g)
    standard_error = estimates.std().item() / math.sqrt(len(estimates))
    assert abs(estimates.mean().item() - bound) < 4 * standard_error
    assert standard_error < 0.01


def test_the_bound_splits_over_the_positions_of_the_sequence():
    # Same integral as the two-token case, position by position: position 1 costs
    # 1/2 * (-ln Q1[mask][4] - ln Q1[5][4]) = 1/2 * (-ln 0.6 - ln 0.2) and
    # position 2 costs 1/2 * (-ln Q2[mask][5] - ln Q2[4][5]) = 1/2 * (-ln 0.5 - ln 0.1).
    first = 0.5 * (-math.log(0.6) - math.log(0.2))
    second = 0.5 * (-math.log(0.5) - math.log(0.1))
    assert first == pytest.approx(1.060132, abs=1e-6)
    assert second == pytest.approx(1.497866, abs=1e-6)
    assert first + second == pytest.approx(2.557998, abs=1e-6)
    x = torch.tensor([[4, 5]]).repeat(300_000, 1)
    keep = torch.tensor([[True, False]]).repeat(300_000, 1)
    g = torch.Generator().manual_seed(2)
    parts = diffusion.nelbo_parts(TwoTokens(), x, g, keep)
    for estimates, expected in zip(parts, (first, second), strict=True):
        standard_error = estimates.std().item() / math.sqrt(len(estimates))
        assert abs(estimates.mean().item() - expected) < 4 * standard_error
        assert standard_error < 0.01
    # The same draws as nelbo, so the two rows add up to it sequence by sequence.
    g = torch.Generator().manual_seed(2)
    assert torch.allclose(parts.sum(dim=0), diffusion.nelbo(TwoTokens(), x, g))


def test_several_draws_average_the_estimates_of_one_draw():
    # Four draws taken from one generator, so the estimate of each sequence is
    # the mean of the four single-draw estimates that generator gives in a row.
    x = torch.tensor([[4, 5]]).repeat(64, 1)
    keep = torch.tensor([[True, False]]).repeat(64, 1)
    model = TwoTokens()
    g = torch.Generator().manual_seed(7)
    parts = diffusion.nelbo_parts(model, x, g, keep, draws=4)
    g = torch.Generator().manual_seed(7)
    one_by_one = torch.stack(
        [diffusion.nelbo_parts(model, x, g, keep) for _ in range(4)]
    )
    assert torch.allclose(parts, one_by_one.mean(dim=0), atol=1e-6)
    g = torch.Generator().manual_seed(7)
    assert torch.allclose(parts.sum(dim=0), diffusion.nelbo(model, x, g, draws=4))


class Probe(nn.Module):
    """Uniform logits; records the share of masked tokens at every call."""

    def __init__(self):
        super().__init__()
        self.mask_share = []

    def forward(self, z):
        self.mask_share.append((z == MASK_ID).float().mean().item())
        return torch.zeros(*z.shape, VOCAB)


def test_sample_unmasks_at_the_rate_of_the_linear_schedule():
    probe = Probe()
    out = diffusion.sample(probe, 400, 50, 4, 1.0, torch.Generator().manual_seed(0))
    # Before call i a token is still masked with probability (4 - i) / 4.
    for seen, expected in zip(probe.mask_share, (1.0, 0.75, 0.5, 0.25), strict=True):
        assert abs(seen - expected) < 0.015
    assert (out == MASK_ID).sum() == 0
    assert (out == BOS_ID).sum() == 0


def test_sample_with_one_step_is_a_single_call_that_unmasks_everything():
    probe = Probe()
    out = diffusion.sample(probe, 10, 6, 1, 1.0, torch.Generator().manual_seed(0))
    assert len(probe.mask_share) == 1
    assert (out == MASK_ID).sum() == 0


def test_sampler_reproduces_the_likelihood_of_the_two_token_model():
    # Exact probabilities of the two-token model, by the two unmasking orders:
    #   p(a, b) = 1/2 * Q1[mask][a] * Q2[a][b] + 1/2 * Q2[mask][b] * Q1[b][a]
    exact = {
        (4, 4): 0.5 * 0.6 * 0.9 + 0.5 * 0.5 * 0.7,
        (4, 5): 0.5 * 0.6 * 0.1 + 0.5 * 0.5 * 0.2,
        (5, 4): 0.5 * 0.4 * 0.3 + 0.5 * 0.5 * 0.3,
        (5, 5): 0.5 * 0.4 * 0.7 + 0.5 * 0.5 * 0.8,
    }
    assert sum(exact.values()) == pytest.approx(1.0)
    steps, n = 100, 100_000
    out = diffusion.sample(
        TwoTokens(), n, 2, steps, 1.0, torch.Generator().manual_seed(3)
    )
    # Two tokens unmask in the same step with probability 1/steps, which moves any
    # cell by at most 1/steps; the rest is sampling error.
    for (a, b), p in exact.items():
        share = ((out[:, 0] == a) & (out[:, 1] == b)).float().mean().item()
        assert abs(share - p) < 1 / steps + 4 * math.sqrt(p * (1 - p) / n)


def test_training_loss_is_the_bound_per_position():
    model = OneToken((0.5, 0.3, 0.2))
    x = torch.full((4000, 1), 4)
    g = torch.Generator().manual_seed(4)
    loss = diffusion.loss(model, x, g)
    # One position, so the loss is the bound itself; all sequences show symbol 4,
    # whose cost is -ln 0.5.
    assert abs(loss.item() - math.log(2)) < 0.1


def test_estimator_matches_the_exact_bound_of_a_random_denoiser():
    # The denoiser has no time input, so the expected loss at time t is a
    # polynomial in t: the sum over the 2**L masks of t**k * (1 - t)**(L - k) times
    # the masked loss, k being the number of masked tokens. Divided by t it has
    # degree L - 1, and Gauss-Legendre quadrature with L nodes integrates it exactly.
    torch.manual_seed(0)
    model = Transformer(
        VOCAB, 5, causal=False, d_model=16, n_layers=1, n_heads=2, d_ff=32
    )
    x = torch.tensor([[4, 5, 6, 5, 4]])
    length = x.shape[1]
    masks = torch.tensor(list(itertools.product([False, True], repeat=length)))
    with torch.no_grad():
        losses = diffusion.masked_nll(model, x.repeat(len(masks), 1), masks)
    counts = masks.sum(dim=1)
    nodes, weights = np.polynomial.legendre.leggauss(length)
    exact = 0.0
    for node, weight in zip(nodes, weights, strict=True):
        t = 0.5 * (node + 1)
        probability = t**counts * (1 - t) ** (length - counts)
        exact += 0.5 * weight * float((probability * losses).sum()) / t
    g = torch.Generator().manual_seed(5)
    with torch.no_grad():
        estimates = diffusion.nelbo(model, x.repeat(200_000, 1), g)
    standard_error = estimates.std().item() / math.sqrt(len(estimates))
    assert abs(estimates.mean().item() - exact) < 4 * standard_error
    assert standard_error < 0.05
