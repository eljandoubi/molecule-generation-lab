"""Sampling and likelihood of a trained model of either family."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from molecule_generation import autoregressive, diffusion
from molecule_generation.tokenizers import PAD_ID, Vocabulary

SAMPLE_CHUNK = 250


def nll_draws(
    family: str,
    model: nn.Module,
    x: Tensor,
    draws: int,
    seed: int,
    chunk: int = SAMPLE_CHUNK,
) -> Tensor:
    """Per-molecule NLL in nats, shape (draws, n); one exact row for the AR model."""
    generator = torch.Generator().manual_seed(seed)
    rows = []
    with torch.no_grad():
        for start in range(0, len(x), chunk):
            part = x[start : start + chunk]
            if family == "autoregressive":
                rows.append(autoregressive.sequence_nll(model, part)[None])
            else:
                rows.append(
                    torch.stack(
                        [diffusion.nelbo(model, part, generator) for _ in range(draws)]
                    )
                )
    return torch.cat(rows, dim=1)


def summarize_draws(estimates: Tensor) -> tuple[Tensor, float]:
    """Per-molecule means over draws and the Monte Carlo SE of their average."""
    draws, n = estimates.shape
    if draws == 1:
        return estimates[0], 0.0
    variance = estimates.var(dim=0, unbiased=True)
    return estimates.mean(dim=0), float((variance.sum() / draws).sqrt() / n)


def strings_of(samples: Tensor, vocab: Vocabulary) -> list[str]:
    """The string of each sample: its tokens before the first end or padding token."""
    return ["".join(vocab.decode(row)) for row in samples.tolist()]


def autoregressive_calls(samples: Tensor, chunk: int = SAMPLE_CHUNK) -> list[int]:
    """Network calls each chunk took: the sampler stops at its longest sequence."""
    lengths = (samples != PAD_ID).sum(dim=1)
    return [int(lengths[i : i + chunk].max()) for i in range(0, len(samples), chunk)]


def draw_samples(
    family: str,
    model: nn.Module,
    n: int,
    length: int,
    *,
    steps: int,
    temperature: float,
    seed: int,
    chunk: int = SAMPLE_CHUNK,
) -> Tensor:
    """n padded sequences drawn chunk by chunk from one generator seeded by seed."""
    generator = torch.Generator().manual_seed(seed)
    parts = []
    for start in range(0, n, chunk):
        size = min(chunk, n - start)
        if family == "autoregressive":
            parts.append(
                autoregressive.sample(model, size, length, temperature, generator)
            )
        else:
            parts.append(
                diffusion.sample(model, size, length, steps, temperature, generator)
            )
    return torch.cat(parts)
