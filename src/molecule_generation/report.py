"""The tables and headline numbers of the README, rendered from results/."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from molecule_generation import experiment as ex
from molecule_generation.generation import SAMPLE_CHUNK
from molecule_generation.metrics import UNIQUE_K
from molecule_generation.stats import bootstrap_mean_ci, bootstrap_ratio_ci, mean_std

RESULTS = ex.ROOT / "results"
NAMES = {"smiles": "SMILES", "selfies": "SELFIES"}
COLD, HOT = 0.7, 1.15


def label(representation: str, family: str) -> str:
    return f"{NAMES[representation]} {family}"


def _read(path: Path):
    return json.loads(path.read_text())


def load_results(root: Path = RESULTS) -> dict:
    """Every result file as one dictionary keyed like the files are named."""
    results = {
        "data": _read(root / "data_subset.json"),
        "pilot": _read(root / "pilot_lr.json"),
        "property": _read(root / "property_check.json"),
        "robustness": _read(root / "selfies_robustness.json"),
        "runs": {},
        "e1": {},
        "temperature": {},
        "nll": {},
        "padding": {},
        "steps": {},
        "budget": {},
        "tokens": {},
    }
    for representation, family in ex.CONFIGS:
        name = ex.config_name(representation, family)
        for seed in ex.SEEDS:
            stem = f"{name}_seed{seed}"
            results["runs"][name, seed] = _read(root / "runs" / f"{stem}.json")
            results["e1"][name, seed] = _read(root / "e1" / f"{stem}.json")
            results["temperature"][name, seed] = _read(
                root / "temperature" / f"{stem}.json"
            )
            results["nll"][name, seed] = np.load(root / "nll" / f"{stem}.npy")
    for representation in ex.REPRESENTATIONS:
        path = root / "nll" / f"tokens_{representation}.npy"
        results["tokens"][representation] = np.load(path)
        name = ex.config_name(representation, "diffusion")
        for seed in ex.SEEDS:
            parts = root / "padding" / f"{name}_seed{seed}.npy"
            results["padding"][name, seed] = np.load(parts)
    for seed in ex.SEEDS:
        results["steps"][seed] = _read(root / "steps" / f"seed{seed}.json")
    for representation, family in ex.CONFIGS:
        name = ex.config_name(representation, family)
        results["budget"][name] = _read(root / "budget" / f"{name}_seed0.json")
    return results


def mean_text(values, digits: int = 1, scale: float = 1.0) -> str:
    """The mean over seeds as text, n/a when a value is undefined."""
    if not values or any(v is None for v in values):
        return "n/a"
    return f"{mean_std([v * scale for v in values])[0]:.{digits}f}"


def cell(values, digits: int = 1, scale: float = 1.0) -> str:
    """Mean and, in brackets, the sample standard deviation over seeds."""
    if not values or any(v is None for v in values):
        return "n/a"
    mean, std = mean_std([v * scale for v in values])
    return f"{mean:.{digits}f} ({std:.{digits}f})"


def table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _metric(results: dict, name: str, key: str, group: str = "metrics") -> list:
    return [results["e1"][name, s][group][key] for s in ex.SEEDS]


def uniqueness_cell(metrics: list[dict]) -> str:
    """Unique % over seeds and the mean number of valid samples behind it."""
    text = cell([m["uniqueness"] for m in metrics], 2, 100)
    used = float(np.mean([min(m["valid"], UNIQUE_K) for m in metrics]))
    return text if text == "n/a" else f"{text} of {used:,.0f}"


def table_data(results: dict) -> str:
    data = results["data"]
    counts, share = data["counts"], data["share_dropped_of_processed"]
    lengths, vocab = data["train_token_lengths"], data["vocabulary_size"]
    sizes = " / ".join(f"{data['sizes'][k]:,}" for k in ("train", "val", "test"))
    dropped = " / ".join(
        f"{100 * share[k]:.2f} %" for k in ("smiles", "selfies", "either")
    )
    tokens = " / ".join(
        f"{lengths[r]['mean']:.1f} ({lengths[r]['p95']})" for r in ex.REPRESENTATIONS
    )
    rows = [
        ["Rows of the file processed", f"{counts['processed']:,}"],
        ["Molecules kept", f"{counts['kept']:,}"],
        ["Train / validation / test", sizes],
        ["Failed the SELFIES round trip", f"{counts['failed']:,}"],
        ["Dropped for over 56 tokens: SMILES / SELFIES / either", dropped],
        [
            "Skipped for a token absent from the training set",
            f"{counts['unseen_token']}",
        ],
        [
            "Vocabulary with 4 special tokens: SMILES / SELFIES",
            f"{vocab['smiles']} / {vocab['selfies']}",
        ],
        [
            "Training tokens per molecule, mean (95th percentile): SMILES / SELFIES",
            tokens,
        ],
    ]
    return table(["Item", "Value"], rows)


def table_pilot(results: dict) -> str:
    pilot = results["pilot"]
    rows = [
        [
            run["family"],
            f"{run['peak_lr']:g}",
            f"{run['validation_nll_per_molecule']:.1f}",
            f"{run['monte_carlo_se']:.1f}",
            "yes" if pilot["chosen"][run["family"]] == run["peak_lr"] else "no",
        ]
        for run in pilot["runs"]
    ]
    headers = [
        "Family",
        "Peak rate",
        "Validation NLL per molecule",
        "Monte Carlo SE",
        "Chosen",
    ]
    return table(headers, rows)


def table_e1(results: dict) -> str:
    rows = []
    for representation, family in ex.CONFIGS:
        name = ex.config_name(representation, family)

        def column(key, digits, scale=1.0, name=name):
            return cell(_metric(results, name, key), digits, scale)

        rows.append(
            [
                label(representation, family),
                column("validity", 2, 100),
                uniqueness_cell([results["e1"][name, s]["metrics"] for s in ex.SEEDS]),
                column("novelty", 2, 100),
                column("valid_distinct_new", 2, 100),
                column("internal_diversity", 3),
                column("w1_logp", 3),
                column("w1_qed", 3),
                column("scaffold_novelty", 1, 100),
            ]
        )
    headers = [
        "Configuration",
        "Valid %",
        "Unique %",
        "Novel %",
        "Valid, distinct, new %",
        "IntDiv",
        "W1 logP",
        "W1 QED",
        "New scaffolds %",
    ]
    reached = sum(
        valid >= UNIQUE_K
        for representation, family in ex.CONFIGS
        for valid in _metric(results, ex.config_name(representation, family), "valid")
    )
    runs = len(ex.CONFIGS) * len(ex.SEEDS)
    caption = (
        "Unique % is the share of distinct molecules among the valid samples, and "
        "'of N' their mean number over the three seeds. The unique@"
        f"{UNIQUE_K:,} metric of MOSES asks for {UNIQUE_K:,} valid samples, which "
        f"{reached} of the {runs} runs reaches, so the cells rest on different "
        "numbers of molecules."
    )
    return table(headers, rows) + "\n\n" + caption


def _per_token(vector: np.ndarray, tokens: np.ndarray) -> float:
    return float(vector.sum() / tokens.sum())


def nll_statistics(results: dict, representation: str) -> dict:
    """Autoregressive NLL, diffusion bound and their gap for one representation."""
    ar = ex.config_name(representation, "autoregressive")
    diff = ex.config_name(representation, "diffusion")
    tokens = results["tokens"][representation].astype(float)
    ar_vectors = [results["nll"][ar, s].astype(float) for s in ex.SEEDS]
    diff_vectors = [results["nll"][diff, s].astype(float) for s in ex.SEEDS]
    gap = np.mean(diff_vectors, axis=0) - np.mean(ar_vectors, axis=0)
    interval = bootstrap_ratio_ci(gap, tokens, ex.BOOTSTRAPS, ex.STATS_SEED)
    return {
        "ar_per_token": [_per_token(v, tokens) for v in ar_vectors],
        "diffusion_per_token": [_per_token(v, tokens) for v in diff_vectors],
        "ar_per_molecule": [float(v.mean()) for v in ar_vectors],
        "diffusion_per_molecule": [float(v.mean()) for v in diff_vectors],
        "gap": float(gap.sum() / tokens.sum()),
        "interval": interval,
        "gap_per_seed": [
            float((d.sum() - a.sum()) / tokens.sum())
            for d, a in zip(diff_vectors, ar_vectors, strict=True)
        ],
        "monte_carlo_se": [
            results["e1"][diff, s]["nll"]["monte_carlo_se_per_molecule"]
            for s in ex.SEEDS
        ],
    }


def table_nll(results: dict) -> str:
    rows = []
    for representation in ex.REPRESENTATIONS:
        s = nll_statistics(results, representation)
        low, high = s["interval"]
        rows.append(
            [
                NAMES[representation],
                cell(s["ar_per_token"], 3),
                cell(s["diffusion_per_token"], 3),
                f"{s['gap']:+.3f} [{low:+.3f}, {high:+.3f}]",
                ", ".join(f"{g:+.3f}" for g in s["gap_per_seed"]),
                "above zero" if low > 0 else "not above zero",
            ]
        )
    headers = [
        "Representation",
        "Autoregressive NLL per token",
        "Diffusion bound per token",
        "Gap per token [95% interval]",
        "Gap per seed",
        "Interval",
    ]
    return table(headers, rows)


def table_nll_molecule(results: dict) -> str:
    rows = []
    for representation in ex.REPRESENTATIONS:
        s = nll_statistics(results, representation)
        tokens = results["tokens"][representation]
        rows.append(
            [
                NAMES[representation],
                f"{tokens.mean():.1f}",
                cell(s["ar_per_molecule"], 2),
                cell(s["diffusion_per_molecule"], 2),
                f"{np.mean(s['monte_carlo_se']):.3f}",
            ]
        )
    headers = [
        "Representation",
        "Predicted tokens per molecule",
        "Autoregressive NLL, nats per molecule",
        "Diffusion bound, nats per molecule",
        "Monte Carlo SE of the bound",
    ]
    return table(headers, rows)


def padding_statistics(results: dict, representation: str) -> dict:
    """The bound of one representation split between real and padding positions."""
    name = ex.config_name(representation, "diffusion")
    ar = ex.config_name(representation, "autoregressive")
    tokens = results["tokens"][representation].astype(float)
    padded = ex.LENGTH - tokens
    parts = np.mean([results["padding"][name, s] for s in ex.SEEDS], axis=0)
    real, padding = parts[0].astype(float), parts[1].astype(float)
    ar_vectors = [results["nll"][ar, s].astype(float) for s in ex.SEEDS]
    gap = real - np.mean(ar_vectors, axis=0)
    return {
        "padded_positions": float(padded.mean()),
        "share": float(padding.sum() / (real + padding).sum()),
        "per_padded_position": float(padding.sum() / padded.sum()),
        "real_per_token": float(real.sum() / tokens.sum()),
        "gap": float(gap.sum() / tokens.sum()),
        "interval": bootstrap_ratio_ci(gap, tokens, ex.BOOTSTRAPS, ex.STATS_SEED),
    }


def table_padding(results: dict) -> str:
    rows = []
    for representation in ex.REPRESENTATIONS:
        s = padding_statistics(results, representation)
        low, high = s["interval"]
        rows.append(
            [
                NAMES[representation],
                f"{s['padded_positions']:.1f}",
                f"{100 * s['share']:.1f}",
                f"{s['per_padded_position']:.3f}",
                f"{s['real_per_token']:.3f}",
                f"{s['gap']:+.3f} [{low:+.3f}, {high:+.3f}]",
            ]
        )
    headers = [
        "Representation",
        "Padded positions per molecule",
        "Padding share of the bound %",
        "Bound per padded position",
        "Bound per token, real positions only",
        "Gap over the real positions [95% interval]",
    ]
    return table(headers, rows)


OUTCOMES = ("strings", "valid", "decoder_error", "empty", "rdkit_failure")


def table_robustness(results: dict) -> str:
    robust = results["robustness"]
    rows = []
    for representation in ex.REPRESENTATIONS:
        counts = robust[representation]
        share = 100 * counts["valid"] / counts["strings"]
        rows.append(
            [f"Random {NAMES[representation]} strings"]
            + [f"{counts[k]:,}" for k in OUTCOMES]
            + [f"{share:.2f}"]
        )
    for representation in ex.REPRESENTATIONS:
        for family in ex.FAMILIES:
            name = ex.config_name(representation, family)
            total = {
                k: sum(results["e1"][name, s]["outcomes"][k] for s in ex.SEEDS)
                for k in OUTCOMES
            }
            share = 100 * total["valid"] / total["strings"]
            rows.append(
                [f"{NAMES[representation]} samples, {family}"]
                + [f"{total[k]:,}" for k in OUTCOMES]
                + [f"{share:.2f}"]
            )
    headers = ["Set", "Strings", "Valid", "Decoder error", "Empty", "RDKit failure"]
    versions = robust["versions"]
    caption = "Measured with " + ", ".join(
        f"{name} {versions[name]}" for name in ("python", "selfies", "rdkit")
    )
    return table([*headers, "Valid %"], rows) + "\n\n" + caption + "."


def temperature_verdict(results: dict, name: str) -> list[bool]:
    """Per seed: validity falls and novelty rises from the lowest to highest tau."""
    held = []
    for seed in ex.SEEDS:
        rows = results["temperature"][name, seed]["rows"]
        cold, hot = rows[str(COLD)]["metrics"], rows[str(HOT)]["metrics"]
        defined = cold["novelty"] is not None and hot["novelty"] is not None
        held.append(
            defined
            and cold["validity"] > hot["validity"]
            and cold["novelty"] < hot["novelty"]
        )
    return held


def table_temperature(results: dict) -> str:
    rows = []
    for representation, family in ex.CONFIGS:
        name = ex.config_name(representation, family)
        cells = []
        for tau in ex.TEMPERATURES:
            metrics = [
                results["temperature"][name, s]["rows"][str(tau)]["metrics"]
                for s in ex.SEEDS
            ]
            valid = mean_text([m["validity"] for m in metrics], 2, 100)
            unique = mean_text([m["uniqueness"] for m in metrics], 2, 100)
            novel = mean_text([m["novelty"] for m in metrics], 2, 100)
            w1 = mean_text([m["w1_logp"] for m in metrics], 2)
            cells.append(f"{valid} / {unique} / {novel} / {w1}")
        held = temperature_verdict(results, name)
        rows.append(
            [label(representation, family), *cells, f"{sum(held)} of {len(held)} seeds"]
        )
    headers = ["Configuration"] + [f"tau {t:g}" for t in ex.TEMPERATURES]
    counts = [
        results["temperature"][ex.config_name(r, f), s]["rows"][str(tau)]["metrics"][
            "valid"
        ]
        for r, f in ex.CONFIGS
        for tau in ex.TEMPERATURES
        for s in ex.SEEDS
    ]
    caption = (
        "Each cell is valid % / unique % / novel % / W1 distance of logP to the "
        "test set over the valid samples, the mean of 3 seeds. The last three "
        f"numbers rest on the valid samples of a run, {min(counts):,} to "
        f"{max(counts):,} of the {ex.SWEEP_SAMPLES:,} drawn."
    )
    return table([*headers, "Hypothesis holds in"], rows) + "\n\n" + caption


def table_steps(results: dict) -> str:
    first = results["steps"][ex.SEEDS[0]]
    keys = [(row["family"], row["network_calls"]) for row in first["rows"]]
    rows = []
    for family, calls in keys:
        entries = [
            row
            for seed in ex.SEEDS
            for row in results["steps"][seed]["rows"]
            if (row["family"], row["network_calls"]) == (family, calls)
        ]
        metrics = [e["metrics"] for e in entries]
        name = "autoregressive" if family == "autoregressive" else "diffusion"
        measured = [c for e in entries for c in e["calls_per_chunk"] or []]
        rows.append(
            [
                name,
                f"{np.mean(measured):.1f}" if measured else str(calls),
                cell([m["validity"] for m in metrics], 2, 100),
                cell([m["novelty"] for m in metrics], 2, 100),
                cell([m["valid_distinct_new"] for m in metrics], 2, 100),
                cell([m["w1_logp"] for m in metrics], 3),
                cell([m["w1_qed"] for m in metrics], 3),
                cell([e["seconds_for_2000"] / 2 for e in entries], 1),
            ]
        )
    same = [
        row["same_as_e1_first_2000"]
        for seed in ex.SEEDS
        for row in results["steps"][seed]["rows"]
        if row["same_as_e1_first_2000"] is not None
    ]
    headers = [
        "Sampler",
        "Network calls",
        "Valid %",
        "Novel %",
        "Valid, distinct, new %",
        "W1 logP",
        "W1 QED",
        "Seconds per 1,000",
    ]
    loads = [results["steps"][seed]["loadavg_end"][0] for seed in ex.SEEDS]
    caption = (
        f"Representation: {NAMES[first['representation']]}, 2,000 samples per seed. "
        "The diffusion counts are exact; the autoregressive sampler stops a chunk of "
        f"{SAMPLE_CHUNK} when every sequence in it has ended, so its count is the "
        "mean over the chunks of the three seeds. "
        "The autoregressive samples and the 32-step diffusion samples were drawn a "
        f"second time here and matched the first 2,000 samples of E1 in {sum(same)} "
        f"of {len(same)} runs. One-minute load average at the end of these runs: "
        f"{min(loads):.1f} to {max(loads):.1f}."
    )
    return table(headers, rows) + "\n\n" + caption


def table_budget(results: dict) -> str:
    rows = []
    for representation, family in ex.CONFIGS:
        name = ex.config_name(representation, family)
        short = results["e1"][name, 0]
        long = results["budget"][name]
        ar = ex.config_name(representation, "autoregressive")
        ar_nll = (
            results["e1"][ar, 0]["nll"]["nll_per_token"],
            results["budget"][ar]["nll"]["nll_per_token"],
        )
        for i, (steps, metrics, nll) in enumerate(
            (
                (ex.STEPS, short["first_2000"], short["nll"]),
                (long["steps"], long["metrics"], long["nll"]),
            )
        ):
            gap = nll["nll_per_token"] - ar_nll[i]
            rows.append(
                [
                    label(representation, family),
                    f"{steps:,}",
                    mean_text([metrics["validity"]], 2, 100),
                    mean_text([metrics["valid_distinct_new"]], 2, 100),
                    mean_text([metrics["w1_logp"]], 3),
                    mean_text([metrics["w1_qed"]], 3),
                    f"{nll['nll_per_token']:.3f}",
                    "-" if family == "autoregressive" else f"{gap:+.3f}",
                ]
            )
    headers = [
        "Configuration",
        "Steps",
        "Valid %",
        "Valid, distinct, new %",
        "W1 logP",
        "W1 QED",
        "NLL or bound per token",
        "Gap per token",
    ]
    return table(headers, rows)


def _logged(run: dict, step: int) -> float:
    """Validation NLL per molecule that the run logged at the step."""
    return next(e["value"] for e in run["evaluations"] if e["step"] == step)


def table_compute(results: dict) -> str:
    rows = []
    for representation, family in ex.CONFIGS:
        name = ex.config_name(representation, family)
        runs = [results["runs"][name, s] for s in ex.SEEDS]
        evals = [results["e1"][name, s] for s in ex.SEEDS]
        rows.append(
            [
                label(representation, family),
                f"{runs[0]['parameters']:,}",
                f"{runs[0]['peak_lr']:g}",
                cell([r["seconds"] for r in runs], 0),
                cell([e["sampling_seconds"] for e in evals], 0),
                " / ".join(
                    mean_text([_logged(r, step) for r in runs], 1)
                    for step in (600, 1200)
                ),
            ]
        )
    headers = [
        "Configuration",
        "Parameters",
        "Peak rate",
        "Training s, 1,200 steps",
        "Sampling s, 10,000",
        "Validation NLL at step 600 / 1,200",
    ]
    loads = [r["loadavg_end"][0] for r in results["runs"].values()]
    training_peak = max(r["max_rss_mb"] for r in results["runs"].values())
    evaluation_peak = max(e["max_rss_mb"] for e in results["e1"].values())
    caption = (
        "One-minute load average at the end of the training runs: "
        f"{min(loads):.0f} to {max(loads):.0f} on a shared 10-core machine, "
        "so the timings are rough. Resident memory is read as the peak of a whole "
        "process, not of one run: the process that trained the twelve runs peaked "
        f"at {training_peak:,.0f} MB and the process that sampled and scored them "
        f"at {evaluation_peak:,.0f} MB."
    )
    return table(headers, rows) + "\n\n" + caption


def table_property(results: dict) -> str:
    prop = results["property"]
    rows = [
        [
            name,
            f"{prop[key]['mean_abs_difference']:.4f}",
            f"{prop[key]['max_abs_difference']:.4f}",
            f"{100 * prop[key]['share_within_tolerance']:.1f}",
            f"{prop[key]['pearson']:.5f}",
        ]
        for name, key in (("logP", "logp"), ("qed", "qed"))
    ]
    tolerance = prop["logp"]["tolerance"]
    headers = [
        "Column",
        "Mean absolute difference",
        "Largest difference",
        f"Share of rows within {tolerance:g} (%)",
        "Correlation",
    ]
    return table(headers, rows)


def headline(results: dict) -> str:
    names = {(r, f): ex.config_name(r, f) for r, f in ex.CONFIGS}
    share = {
        key: mean_std(_metric(results, name, "valid_distinct_new"))[0]
        for key, name in names.items()
    }
    share_text = ", ".join(f"{label(*key)} {100 * share[key]:.1f} %" for key in names)
    gaps = {r: nll_statistics(results, r) for r in ex.REPRESENTATIONS}
    gap_text = ", ".join(
        f"{NAMES[r]} {g['gap']:+.3f} [{g['interval'][0]:+.3f}, {g['interval'][1]:+.3f}]"
        for r, g in gaps.items()
    )
    robust = results["robustness"]
    lines = [
        "- The share of the 10,000 samples that are valid, distinct and new "
        f"molecules, mean of 3 seeds, is {share_text}.",
        "- The diffusion bound minus the exact autoregressive NLL, per token, with a "
        f"95% interval over test molecules, is {gap_text} nats.",
        f"- {robust['selfies']['valid']:,} of {robust['selfies']['strings']:,} random "
        "SELFIES strings of 5 to 40 tokens decode to a molecule that RDKit parses, "
        f"against {robust['smiles']['valid']:,} of {robust['smiles']['strings']:,} "
        "random SMILES token strings.",
    ]
    return "\n".join(lines)


def seed_differences(results: dict, first: str, second: str, key: str) -> list:
    """Per seed, the metric of the first configuration minus that of the second."""
    a, b = _metric(results, first, key), _metric(results, second, key)
    if any(v is None for v in a + b):
        return []
    return [x - y for x, y in zip(a, b, strict=True)]


PAIRS = [
    ("SELFIES minus SMILES, autoregressive", "selfies-ar", "smiles-ar"),
    ("SELFIES minus SMILES, diffusion", "selfies-diffusion", "smiles-diffusion"),
    ("Diffusion minus autoregressive, SMILES", "smiles-diffusion", "smiles-ar"),
    ("Diffusion minus autoregressive, SELFIES", "selfies-diffusion", "selfies-ar"),
]
PAIRED_METRICS = [
    ("validity", "Valid, points", 100, 2),
    ("novelty", "Novel, points", 100, 2),
    ("valid_distinct_new", "Valid, distinct, new, points", 100, 2),
    ("internal_diversity", "IntDiv", 1, 3),
    ("w1_logp", "W1 logP", 1, 3),
]


def table_paired(results: dict) -> str:
    rows = []
    for text, first, second in PAIRS:
        cells = []
        for key, _, scale, digits in PAIRED_METRICS:
            diffs = [d * scale for d in seed_differences(results, first, second, key)]
            if not diffs:
                cells.append("n/a")
                continue
            low, high = bootstrap_mean_ci(diffs, ex.BOOTSTRAPS, ex.STATS_SEED)
            mean = float(np.mean(diffs))
            cells.append(f"{mean:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]")
        rows.append([text, *cells])
    headers = ["Comparison", *[name for _, name, _, _ in PAIRED_METRICS]]
    return table(headers, rows)


def verdicts(results: dict) -> str:
    """One line per statement of the claims table, worded from the measured counts."""
    robust = results["robustness"]["selfies"]
    names = [ex.config_name("selfies", f) for f in ex.FAMILIES]
    total = sum(
        results["e1"][n, s]["outcomes"]["strings"] for n in names for s in ex.SEEDS
    )
    valid = sum(
        results["e1"][n, s]["outcomes"]["valid"] for n in names for s in ex.SEEDS
    )
    s1_holds = robust["valid"] == robust["strings"] and valid == total
    failed = {
        k: sum(results["e1"][n, s]["outcomes"][k] for n in names for s in ex.SEEDS)
        for k in ("decoder_error", "empty", "rdkit_failure")
    }
    s1 = (
        f"- S1, in the form tested: {'holds' if s1_holds else 'does not hold'}. "
        f"{robust['valid']:,} of {robust['strings']:,} random SELFIES strings and "
        f"{valid:,} of {total:,} samples of the trained SELFIES models decode to a "
        f"molecule that RDKit parses. The failed samples: {failed['decoder_error']} "
        f"decoder errors, {failed['empty']} empty strings, "
        f"{failed['rdkit_failure']} RDKit failures."
    )
    above = {
        r: nll_statistics(results, r)["interval"][0] > 0 for r in ex.REPRESENTATIONS
    }
    if all(above.values()):
        where = "above zero for both representations"
    elif not any(above.values()):
        where = "not above zero for either representation"
    else:
        where = ", ".join(
            f"{'above' if is_above else 'not above'} zero for {NAMES[r]}"
            for r, is_above in above.items()
        )
    s2 = (
        "- S2, experimental form: the 95% interval of the per-token gap (diffusion "
        f"bound minus exact autoregressive NLL) is {where}."
    )
    kept = [
        label(r, f)
        for r, f in ex.CONFIGS
        if all(temperature_verdict(results, ex.config_name(r, f)))
    ]
    s3 = (
        "- S3, the hypothesis of this repository (validity lower and novelty higher "
        f"at tau {HOT:g} than at tau {COLD:g}): holds in all three seeds for "
        f"{len(kept)} of {len(ex.CONFIGS)} configurations"
        + (f", {'; '.join(kept)}" if kept else "")
        + "."
    )
    return "\n".join([s1, s2, s3])


TABLES = {
    "headline": headline,
    "verdicts": verdicts,
    "paired": table_paired,
    "data": table_data,
    "pilot": table_pilot,
    "compute": table_compute,
    "e1": table_e1,
    "nll": table_nll,
    "nll_molecule": table_nll_molecule,
    "padding": table_padding,
    "robustness": table_robustness,
    "temperature": table_temperature,
    "steps": table_steps,
    "budget": table_budget,
    "property": table_property,
}


def render(results: dict) -> dict[str, str]:
    """Every named block of the README."""
    return {name: function(results) for name, function in TABLES.items()}


# A block starts and ends with a link reference definition, which readers do not see.
_BLOCK = re.compile(
    r"^\[table-(\w+)\]: # \(begin\)\n\n(.*?)\n\n\[table-\1-end\]: # \(end\)$",
    re.DOTALL | re.MULTILINE,
)


def blocks_in(text: str) -> dict[str, str]:
    """The named blocks found in a README text."""
    return {m.group(1): m.group(2) for m in _BLOCK.finditer(text)}


def splice(text: str, blocks: dict[str, str]) -> str:
    """The README text with every named block replaced by its rendering."""

    def replace(match: re.Match) -> str:
        name = match.group(1)
        return (
            f"[table-{name}]: # (begin)\n\n{blocks[name]}\n\n"
            f"[table-{name}-end]: # (end)"
        )

    return _BLOCK.sub(replace, text)
