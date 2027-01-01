"""Data order, learning-rate schedule and the training loop shared by both families."""

from __future__ import annotations

import math
import os
import resource
import sys
import time
from collections.abc import Callable

import numpy as np
import torch
from torch import Tensor, nn

LossFn = Callable[[nn.Module, Tensor, torch.Generator], Tensor]
Evaluate = Callable[[nn.Module], float]

BETAS = (0.9, 0.98)
WEIGHT_DECAY = 0.01
CLIP = 1.0
FLOOR = 0.1
WINDOW = 20


def batch_indices(n: int, batch_size: int, steps: int, seed: int) -> np.ndarray:
    """Rows used at each step, shape (steps, batch_size), from fresh permutations."""
    rng = np.random.default_rng(seed)
    per_pass = n // batch_size
    passes = -(-steps // per_pass)
    order = np.concatenate(
        [rng.permutation(n)[: per_pass * batch_size] for _ in range(passes)]
    )
    return order[: steps * batch_size].reshape(steps, batch_size)


def learning_rate(
    step: int, peak: float, warmup: int, total: int, floor: float = FLOOR
) -> float:
    """Linear warm-up to the peak, then cosine decay to floor * peak at the end."""
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(total - 1 - warmup, 1)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def make_optimizer(model: nn.Module, peak_lr: float) -> torch.optim.AdamW:
    """AdamW that decays the weight matrices and embeddings but not biases or norms."""
    matrices = [p for p in model.parameters() if p.ndim >= 2]
    vectors = [p for p in model.parameters() if p.ndim < 2]
    groups = [
        {"params": matrices, "weight_decay": WEIGHT_DECAY},
        {"params": vectors, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=peak_lr, betas=BETAS)


def peak_memory_mb() -> float:
    """Peak resident memory of this process in megabytes."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


def window_means(values: list[float], window: int = WINDOW) -> list[float]:
    """Mean of each block of window values; a last short block is kept."""
    return [
        float(np.mean(values[i : i + window])) for i in range(0, len(values), window)
    ]


def fit(
    model: nn.Module,
    loss_fn: LossFn,
    data: Tensor,
    *,
    steps: int,
    batch_size: int,
    seed: int,
    peak_lr: float,
    warmup: int = 60,
    evaluate: Evaluate | None = None,
    eval_every: int = 200,
    log: Callable[[str], None] | None = None,
) -> dict:
    """Train model in place and return the loss curve, evaluations, time and memory."""
    optimizer = make_optimizer(model, peak_lr)
    order = torch.from_numpy(batch_indices(len(data), batch_size, steps, seed))
    generator = torch.Generator().manual_seed(seed)
    losses: list[float] = []
    evaluations: list[dict] = []
    started = time.perf_counter()
    for step in range(steps):
        rate = learning_rate(step, peak_lr, warmup, steps)
        for group in optimizer.param_groups:
            group["lr"] = rate
        loss = loss_fn(model, data[order[step]], generator)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        optimizer.step()
        losses.append(loss.item())
        if evaluate is not None and (step + 1) % eval_every == 0:
            with torch.no_grad():
                value = evaluate(model)
            evaluations.append({"step": step + 1, "value": value})
            if log:
                recent = np.mean(losses[-WINDOW:])
                log(f"step {step + 1} train {recent:.4f} val {value:.3f}")
    return {
        "train_loss_window_means": window_means(losses),
        "window": WINDOW,
        "evaluations": evaluations,
        "seconds": time.perf_counter() - started,
        "loadavg_end": list(os.getloadavg()),
        "max_rss_mb": peak_memory_mb(),
        "final_train_loss": float(np.mean(losses[-WINDOW:])),
    }
