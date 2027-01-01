"""Absorbing-state masked diffusion: the continuous-time bound and the sampler."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from molecule_generation.tokenizers import BOS_ID, MASK_ID

# Zero masking probabilities (Sahoo et al., Sec. 3.2.3): the denoiser never outputs
# the mask token, and never the start token that only the autoregressive model uses.
FORBIDDEN = (BOS_ID, MASK_ID)
MIN_TIME = 1e-6


def log_probs(logits: Tensor) -> Tensor:
    """Log-softmax over every token except the mask and start tokens."""
    return logits.index_fill(-1, torch.tensor(FORBIDDEN), float("-inf")).log_softmax(-1)


def _stratified(n: int, generator: torch.Generator) -> Tensor:
    return (torch.arange(n) + torch.rand(n, generator=generator)) / n


def sample_time(n: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    """Times from a half and half mix of U(0,1) and Beta(1/2,1), with their density."""
    n_uniform = n // 2
    u = torch.cat(
        [
            _stratified(n_uniform, generator),
            _stratified(n - n_uniform, generator) ** 2,
        ]
    )
    t = u[torch.randperm(n, generator=generator)].clamp_min(MIN_TIME)
    weight_uniform = n_uniform / n
    density = weight_uniform + (1 - weight_uniform) * 0.5 / t.sqrt()
    return t, density


def masked_token_nll(model: nn.Module, x: Tensor, masked: Tensor) -> Tensor:
    """Minus the log-probability of the true token at each masked position, else 0."""
    z = torch.where(masked, MASK_ID, x)
    logp = log_probs(model(z)).gather(-1, x.unsqueeze(-1)).squeeze(-1)
    return -torch.where(masked, logp, 0.0)


def masked_nll(model: nn.Module, x: Tensor, masked: Tensor) -> Tensor:
    """Sum over the masked positions of minus the log-probability of the true token."""
    return masked_token_nll(model, x, masked).sum(dim=1)


def nelbo(
    model: nn.Module, x: Tensor, generator: torch.Generator, draws: int = 1
) -> Tensor:
    """Unbiased per-sequence estimate of Eq. (14) of Sahoo et al., alpha(t) = 1 - t."""
    # The weight alpha'(t) / (1 - alpha(t)) is -1/t and a token is masked with
    # probability t; the importance density of t is divided out.
    total = torch.zeros(x.shape[0])
    for _ in range(draws):
        t, density = sample_time(x.shape[0], generator)
        masked = torch.rand(x.shape, generator=generator) < t[:, None]
        total += masked_nll(model, x, masked) / (t * density)
    return total / draws


def nelbo_parts(
    model: nn.Module,
    x: Tensor,
    generator: torch.Generator,
    keep: Tensor,
    draws: int = 1,
) -> Tensor:
    """The bound of nelbo in two rows: the positions of keep, then the others."""
    parts = torch.zeros(2, x.shape[0])
    for _ in range(draws):
        t, density = sample_time(x.shape[0], generator)
        masked = torch.rand(x.shape, generator=generator) < t[:, None]
        token_nll = masked_token_nll(model, x, masked)
        weight = t * density
        parts[0] += torch.where(keep, token_nll, 0.0).sum(dim=1) / weight
        parts[1] += torch.where(keep, 0.0, token_nll).sum(dim=1) / weight
    return parts / draws


def loss(model: nn.Module, x: Tensor, generator: torch.Generator) -> Tensor:
    """Bound estimate per position, averaged over the batch."""
    return nelbo(model, x, generator).mean() / x.shape[1]


@torch.no_grad()
def sample(
    model: nn.Module,
    n: int,
    length: int,
    steps: int,
    temperature: float,
    generator: torch.Generator,
) -> Tensor:
    """Ancestral sampling in steps network calls, unmasking at rate 1/(steps - i)."""
    z = torch.full((n, length), MASK_ID)
    for i in range(steps):
        probs = log_probs(model(z) / temperature).exp()
        drawn = torch.multinomial(
            probs.view(-1, probs.shape[-1]), 1, generator=generator
        )
        unmask = torch.rand(n, length, generator=generator) < 1.0 / (steps - i)
        z = torch.where((z == MASK_ID) & unmask, drawn.view(n, length), z)
    return z
