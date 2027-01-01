"""Exact likelihood, training loss and sampling of the autoregressive model."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from molecule_generation.tokenizers import BOS_ID, EOS_ID, MASK_ID, PAD_ID

# The model never has to emit these, so their probability is removed from the softmax.
FORBIDDEN = (PAD_ID, BOS_ID, MASK_ID)


def log_probs(logits: Tensor) -> Tensor:
    """Log-softmax over the tokens a sequence can contain: symbols and the end token."""
    return logits.index_fill(-1, torch.tensor(FORBIDDEN), float("-inf")).log_softmax(-1)


def shift_right(x: Tensor) -> Tensor:
    """Model input: a start token in front of the sequence without its last token."""
    start = torch.full_like(x[:, :1], BOS_ID)
    return torch.cat([start, x[:, :-1]], dim=1)


def token_nll(model: nn.Module, x: Tensor) -> Tensor:
    """Negative log-probability of each token and the end token, zero on padding."""
    logp = log_probs(model(shift_right(x)))
    nll = -logp.gather(-1, x.unsqueeze(-1)).squeeze(-1)
    return torch.where(x != PAD_ID, nll, 0.0)


def sequence_nll(model: nn.Module, x: Tensor) -> Tensor:
    """Exact negative log-likelihood in nats of each padded sequence."""
    return token_nll(model, x).sum(dim=1)


def loss(model: nn.Module, x: Tensor) -> Tensor:
    """Mean negative log-probability per predicted token of the batch."""
    return token_nll(model, x).sum() / (x != PAD_ID).sum()


@torch.no_grad()
def sample(
    model: nn.Module,
    n: int,
    length: int,
    temperature: float,
    generator: torch.Generator,
) -> Tensor:
    """Draw n padded sequences one token at a time with a key-value cache."""
    ids = torch.full((n, 1), BOS_ID)
    past = None
    out = torch.full((n, length), PAD_ID)
    finished = torch.zeros(n, dtype=torch.bool)
    for position in range(length):
        logits, past = model.step(ids, past, start=position)
        probs = log_probs(logits[:, -1] / temperature).exp()
        drawn = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        drawn = torch.where(finished, PAD_ID, drawn)
        out[:, position] = drawn
        finished |= drawn == EOS_ID
        ids = drawn.unsqueeze(1)
        if finished.all():
            break
    return out
