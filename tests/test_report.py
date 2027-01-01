import numpy as np
import pytest

from molecule_generation import experiment as ex
from molecule_generation.report import (
    blocks_in,
    cell,
    mean_text,
    nll_statistics,
    padding_statistics,
    seed_differences,
    splice,
    table,
    table_budget,
    table_paired,
    temperature_verdict,
    uniqueness_cell,
    verdicts,
)


def test_cell_gives_the_mean_and_the_sample_standard_deviation():
    assert cell([0.5, 0.6, 0.7], 1, 100) == "60.0 (10.0)"
    assert cell([1.0, None, 3.0]) == "n/a"
    assert cell([]) == "n/a"
    assert mean_text([0.5, 0.6, 0.7], 1, 100) == "60.0"
    assert mean_text([None, 1.0]) == "n/a"


def test_the_unique_cell_names_the_molecules_it_was_computed_on():
    # unique@K takes the first 10,000 valid samples, or all of them below that.
    few = [{"uniqueness": 0.5, "valid": 40}] * 3
    assert uniqueness_cell(few) == "50.00 (0.00) of 40"
    many = [{"uniqueness": 0.9, "valid": 20_000}] * 3
    assert uniqueness_cell(many) == "90.00 (0.00) of 10,000"
    assert uniqueness_cell([{"uniqueness": None, "valid": 0}]) == "n/a"


def test_table_has_a_header_a_separator_and_one_line_per_row():
    text = table(["a", "b"], [["1", "2"], ["3", "4"]])
    assert text.splitlines() == ["| a | b |", "| --- | --- |", "| 1 | 2 |", "| 3 | 4 |"]


def test_blocks_are_found_and_replaced_without_touching_the_text_around_them():
    begin, end = "[table-x]: # (begin)", "[table-x-end]: # (end)"
    readme = f"intro\n\n{begin}\n\nold\nlines\n\n{end}\n\noutro\n"
    assert blocks_in(readme) == {"x": "old\nlines"}
    new = splice(readme, {"x": "fresh"})
    assert new == f"intro\n\n{begin}\n\nfresh\n\n{end}\n\noutro\n"
    assert blocks_in(new) == {"x": "fresh"}


def _fake_nll_results():
    tokens = np.array([5, 10, 15])
    ar = np.array([10.0, 20.0, 30.0])
    results = {"tokens": {"smiles": tokens}, "nll": {}, "e1": {}}
    for seed in ex.SEEDS:
        results["nll"]["smiles-ar", seed] = ar.copy()
        results["nll"]["smiles-diffusion", seed] = ar + 1.0
        results["e1"]["smiles-diffusion", seed] = {
            "nll": {"monte_carlo_se_per_molecule": 0.1}
        }
    return results


def test_the_gap_per_token_is_the_summed_gap_over_the_summed_tokens():
    # Every molecule has a bound one nat above the exact value: 3 nats in all
    # over 30 predicted tokens, so 0.1 nats per token for any seed.
    stats = nll_statistics(_fake_nll_results(), "smiles")
    assert stats["gap"] == pytest.approx(0.1)
    assert stats["gap_per_seed"] == pytest.approx([0.1, 0.1, 0.1])
    assert stats["ar_per_token"] == pytest.approx([2.0, 2.0, 2.0])
    assert stats["diffusion_per_token"] == pytest.approx([2.1, 2.1, 2.1])
    low, high = stats["interval"]
    # A resample of three molecules has a ratio of k / (tokens drawn): between
    # 3 / 45 and 3 / 15, so the interval stays inside [0.0667, 0.2] and above 0.
    assert 3 / 45 - 1e-9 <= low <= 0.1 <= high <= 3 / 15 + 1e-9


def _fake_padding_results():
    results = {"tokens": {"smiles": np.array([5, 10, 15])}, "nll": {}, "padding": {}}
    for seed in ex.SEEDS:
        results["nll"]["smiles-ar", seed] = np.array([8.0, 16.0, 24.0])
        results["padding"]["smiles-diffusion", seed] = np.array(
            [[10.0, 20.0, 30.0], [2.0, 4.0, 6.0]]
        )
    return results


def test_the_padding_share_and_the_gap_over_the_real_positions():
    stats = padding_statistics(_fake_padding_results(), "smiles")
    # The molecules have 5, 10 and 15 tokens, so 52, 47 and 42 padded positions.
    assert stats["padded_positions"] == pytest.approx(47.0)
    # Real positions cost 60 nats in all and padding 12: a share of 12 / 72 of the
    # bound, 12 / 141 per padded position and 60 / 30 per token.
    assert stats["share"] == pytest.approx(1 / 6)
    assert stats["per_padded_position"] == pytest.approx(12 / 141)
    assert stats["real_per_token"] == pytest.approx(2.0)
    # The exact values are 8, 16 and 24 nats, so the real positions of the bound
    # are 12 nats above them over the 30 tokens.
    assert stats["gap"] == pytest.approx(0.4)


def _temperature_results(cold, hot):
    rows = {"0.7": {"metrics": cold}, "1.15": {"metrics": hot}}
    return {"temperature": {("c", s): {"rows": rows} for s in ex.SEEDS}}


def test_hypothesis_needs_higher_validity_and_lower_novelty_when_cold():
    cold = {"validity": 0.9, "novelty": 0.5}
    hot = {"validity": 0.6, "novelty": 0.8}
    assert temperature_verdict(_temperature_results(cold, hot), "c") == [True] * 3
    same_novelty = {"validity": 0.6, "novelty": 0.5}
    assert (
        temperature_verdict(_temperature_results(cold, same_novelty), "c")
        == [False] * 3
    )
    undefined = {"validity": 0.0, "novelty": None}
    assert (
        temperature_verdict(_temperature_results(cold, undefined), "c") == [False] * 3
    )


def _metrics(validity):
    return {
        "validity": validity,
        "novelty": 0.5,
        "valid_distinct_new": 0.25,
        "internal_diversity": 0.8,
        "w1_logp": 0.4,
    }


def _paired_results():
    validity = {
        "smiles-ar": 0.8,
        "smiles-diffusion": 0.5,
        "selfies-ar": 0.9,
        "selfies-diffusion": 0.7,
    }
    return {
        "e1": {
            (name, s): {"metrics": _metrics(v)}
            for name, v in validity.items()
            for s in ex.SEEDS
        }
    }


def test_seed_differences_are_first_minus_second_per_seed():
    results = _paired_results()
    assert seed_differences(results, "selfies-ar", "smiles-ar", "validity") == (
        pytest.approx([0.1, 0.1, 0.1])
    )
    results["e1"]["smiles-ar", 1]["metrics"]["validity"] = None
    assert seed_differences(results, "selfies-ar", "smiles-ar", "validity") == []


def test_paired_table_gives_points_with_an_interval():
    lines = table_paired(_paired_results()).splitlines()
    assert lines[0].startswith("| Comparison | Valid, points |")
    assert lines[2].startswith(
        "| SELFIES minus SMILES, autoregressive | +10.00 [+10.00, +10.00] |"
    )
    assert "| +20.00 [+20.00, +20.00] |" in lines[3]
    assert "| -30.00 [-30.00, -30.00] |" in lines[4]
    assert "| -20.00 [-20.00, -20.00] |" in lines[5]


def _verdict_results(selfies_failures=0, gap=1.0, cold_validity=0.9):
    tokens = np.array([5, 10, 15])
    ar = np.array([10.0, 20.0, 30.0])
    results = {
        "robustness": {"selfies": {"strings": 10, "valid": 10}},
        "tokens": {"smiles": tokens, "selfies": tokens},
        "nll": {},
        "e1": {},
        "temperature": {},
    }
    for representation, family in ex.CONFIGS:
        name = ex.config_name(representation, family)
        for seed in ex.SEEDS:
            failures = selfies_failures if representation == "selfies" else 0
            results["e1"][name, seed] = {
                "outcomes": {
                    "strings": 20,
                    "valid": 20 - failures,
                    "decoder_error": 0,
                    "empty": failures,
                    "rdkit_failure": 0,
                },
                "nll": {"monte_carlo_se_per_molecule": 0.1},
            }
            results["nll"][name, seed] = ar + (gap if family == "diffusion" else 0.0)
            good = cold_validity if name == "selfies-ar" else 0.5
            cold = {"validity": good, "novelty": 0.4}
            hot = {"validity": 0.6, "novelty": 0.7}
            rows = {"0.7": {"metrics": cold}, "1.15": {"metrics": hot}}
            results["temperature"][name, seed] = {"rows": rows}
    return results


def test_verdicts_follow_the_counts_of_the_results():
    lines = verdicts(_verdict_results()).splitlines()
    assert lines[0].startswith("- S1, in the form tested: holds.")
    assert "10 of 10 random SELFIES strings and 120 of 120 samples" in lines[0]
    assert "is above zero for both representations." in lines[1]
    assert (
        "holds in all three seeds for 1 of 4 configurations, SELFIES autoregressive."
        in lines[2]
    )


def test_a_single_invalid_selfies_sample_makes_s1_fail():
    lines = verdicts(_verdict_results(selfies_failures=1)).splitlines()
    assert lines[0].startswith("- S1, in the form tested: does not hold.")
    assert "114 of 120 samples" in lines[0]
    assert "0 decoder errors, 6 empty strings, 0 RDKit failures." in lines[0]


def test_a_gap_at_or_below_zero_is_not_above_zero():
    lines = verdicts(_verdict_results(gap=0.0)).splitlines()
    assert "not above zero for either representation." in lines[1]


def test_budget_table_puts_each_configuration_at_two_step_counts():
    short = {
        "first_2000": {
            "validity": 0.5,
            "valid_distinct_new": 0.4,
            "w1_logp": 0.2,
            "w1_qed": 0.02,
        },
        "nll": {"nll_per_token": 0.8},
    }
    long = {
        "steps": 4800,
        "metrics": {
            "validity": 0.7,
            "valid_distinct_new": 0.6,
            "w1_logp": 0.1,
            "w1_qed": 0.01,
        },
        "nll": {"nll_per_token": 0.7},
    }
    short_bound = {**short, "nll": {"nll_per_token": 1.5}}
    long_bound = {**long, "nll": {"nll_per_token": 1.2}}
    names = [ex.config_name(r, f) for r, f in ex.CONFIGS]
    results = {
        "e1": {(n, 0): short_bound if "diffusion" in n else short for n in names},
        "budget": {n: long_bound if "diffusion" in n else long for n in names},
    }
    lines = table_budget(results).splitlines()
    assert len(lines) == 2 + 8
    assert lines[2].startswith("| SMILES autoregressive | 1,200 | 50.00 | 40.00 |")
    assert lines[2].endswith("| 0.200 | 0.020 | 0.800 | - |")
    assert lines[3].startswith("| SMILES autoregressive | 4,800 | 70.00 | 60.00 |")
    assert lines[3].endswith("| 0.100 | 0.010 | 0.700 | - |")
    # The bound minus the autoregressive value of the same representation and steps:
    # 1.5 - 0.8 = +0.7 at 1,200 steps and 1.2 - 0.7 = +0.5 at 4,800 steps.
    assert lines[4].endswith("| 1.500 | +0.700 |")
    assert lines[5].endswith("| 1.200 | +0.500 |")
