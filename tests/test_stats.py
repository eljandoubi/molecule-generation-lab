import numpy as np
import pytest

from molecule_generation.stats import (
    agreement,
    bootstrap_mean_ci,
    bootstrap_ratio_ci,
    mean_std,
)


def test_mean_std_uses_the_sample_standard_deviation():
    # Values 1, 2, 4: mean 7/3, squared deviations sum to 4.6667, divided by 2.
    mean, std = mean_std([1.0, 2.0, 4.0])
    assert mean == pytest.approx(7 / 3)
    assert std == pytest.approx((14 / 3 / 2) ** 0.5)
    assert mean_std([5.0]) == (5.0, 0.0)


def test_bootstrap_of_two_values_spans_both_of_them():
    # A resample of two entries of (0, 1) has mean 0, 1/2 or 1 with probability
    # 1/4, 1/2, 1/4, so the 2.5 and 97.5 percent points are exactly 0 and 1.
    assert bootstrap_mean_ci([0.0, 1.0]) == (0.0, 1.0)


def test_bootstrap_of_three_values_is_their_range():
    # All three resampled entries equal the smallest one with probability 1/27,
    # which is above 2.5 percent, so the interval ends are the extreme values.
    low, high = bootstrap_mean_ci([1.0, 2.0, 6.0])
    assert (low, high) == (1.0, 6.0)


def test_bootstrap_of_a_constant_has_no_width():
    assert bootstrap_mean_ci([3.0] * 50) == (3.0, 3.0)


def test_bootstrap_width_matches_the_normal_approximation():
    values = np.random.default_rng(0).normal(1.0, 2.0, size=4000)
    low, high = bootstrap_mean_ci(values)
    expected = 2 * 1.96 * values.std(ddof=1) / 4000**0.5
    assert high - low == pytest.approx(expected, rel=0.15)
    assert low < values.mean() < high


def test_bootstrap_interval_excludes_zero_for_a_clear_shift():
    values = np.random.default_rng(1).normal(0.3, 1.0, size=2000)
    low, high = bootstrap_mean_ci(values)
    assert low > 0
    assert bootstrap_mean_ci(values, seed=0) == bootstrap_mean_ci(values, seed=0)


def test_ratio_bootstrap_on_two_entries():
    # Numerators 1 and 2 over denominators 1 and 1: a resample of two entries has
    # ratio (2, 3 or 4) / 2, that is 1, 1.5 or 2, with probability 1/4, 1/2, 1/4.
    assert bootstrap_ratio_ci([1.0, 2.0], [1.0, 1.0]) == (1.0, 2.0)


def test_ratio_bootstrap_keeps_numerator_and_denominator_paired():
    # Each entry has ratio exactly 2, so any resample does too.
    numerator = [2.0, 6.0, 10.0]
    denominator = [1.0, 3.0, 5.0]
    assert bootstrap_ratio_ci(numerator, denominator) == (2.0, 2.0)


def test_agreement_on_a_hand_made_pair_of_columns():
    # Gaps are 0, 0.02 and 0.04: mean 0.02, largest 0.04, two of three within 0.03.
    result = agreement([1.0, 2.0, 3.0], [1.0, 2.02, 2.96], tolerance=0.03)
    assert result["rows"] == 3
    assert result["mean_abs_difference"] == pytest.approx(0.02)
    assert result["max_abs_difference"] == pytest.approx(0.04)
    assert result["share_within_tolerance"] == pytest.approx(2 / 3)
    assert result["pearson"] == pytest.approx(1.0, abs=1e-3)


def test_agreement_of_a_linear_relation_has_correlation_one():
    result = agreement([1.0, 2.0, 5.0], [3.0, 5.0, 11.0], tolerance=0.01)
    assert result["pearson"] == pytest.approx(1.0)
    assert result["share_within_tolerance"] == 0.0
