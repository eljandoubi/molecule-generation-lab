"""Mean and spread over seeds, and percentile bootstrap intervals."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

BLOCK = 250


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Mean and sample standard deviation (n - 1 in the denominator)."""
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0


def agreement(a: Sequence[float], b: Sequence[float], tolerance: float) -> dict:
    """How closely two measurements of one quantity agree, row by row."""
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    gap = np.abs(x - y)
    return {
        "rows": len(x),
        "mean_abs_difference": float(gap.mean()),
        "max_abs_difference": float(gap.max()),
        "share_within_tolerance": float((gap <= tolerance).mean()),
        "tolerance": tolerance,
        "pearson": float(np.corrcoef(x, y)[0, 1]),
    }


def _resampled(
    columns: Sequence[np.ndarray], resamples: int, seed: int, statistic
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(columns[0])
    out = []
    for start in range(0, resamples, BLOCK):
        size = min(BLOCK, resamples - start)
        index = rng.integers(0, n, size=(size, n))
        out.append(statistic(*[column[index] for column in columns]))
    return np.concatenate(out)


def _interval(draws: np.ndarray, level: float) -> tuple[float, float]:
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(draws, [tail, 100 - tail])
    return float(low), float(high)


def bootstrap_mean_ci(
    values: Sequence[float], resamples: int = 2000, seed: int = 0, level: float = 0.95
) -> tuple[float, float]:
    """Percentile interval of the mean over resamples with replacement."""
    column = np.asarray(values, dtype=float)
    draws = _resampled([column], resamples, seed, lambda x: x.mean(axis=1))
    return _interval(draws, level)


def bootstrap_ratio_ci(
    numerator: Sequence[float],
    denominator: Sequence[float],
    resamples: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of sum(numerator) / sum(denominator), paired resamples."""
    columns = [np.asarray(numerator, dtype=float), np.asarray(denominator, dtype=float)]
    draws = _resampled(columns, resamples, seed, lambda a, b: a.sum(1) / b.sum(1))
    return _interval(draws, level)
