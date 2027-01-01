"""Three small figures from the result files: E1, the temperature sweep and E2."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from molecule_generation import experiment as ex  # noqa: E402
from molecule_generation.report import label, load_results  # noqa: E402
from molecule_generation.stats import mean_std  # noqa: E402

OUT = ex.ROOT / "results" / "figures"
COLORS = {"smiles-ar": "#1f77b4", "smiles-diffusion": "#ff7f0e"}
COLORS |= {"selfies-ar": "#2ca02c", "selfies-diffusion": "#d62728"}
DPI = 100


def figure_e1(results):
    keys = [
        ("validity", "valid"),
        ("uniqueness", "unique"),
        ("novelty", "novel"),
        ("valid_distinct_new", "valid, distinct, new"),
    ]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    width = 0.2
    for i, (representation, family) in enumerate(ex.CONFIGS):
        name = ex.config_name(representation, family)
        values = [
            [100 * results["e1"][name, s]["metrics"][key] for s in ex.SEEDS]
            for key, _ in keys
        ]
        means = [mean_std(v)[0] for v in values]
        errors = [mean_std(v)[1] for v in values]
        positions = np.arange(len(keys)) + (i - 1.5) * width
        ax.bar(
            positions,
            means,
            width,
            yerr=errors,
            capsize=2,
            color=COLORS[name],
            label=label(representation, family),
        )
    ax.set_xticks(np.arange(len(keys)), [text for _, text in keys])
    ax.set_ylabel("percent of samples (mean and sd of 3 seeds)")
    ax.set_ylim(0, 105)
    ax.legend(fontsize=8, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "e1_samples.png", dpi=DPI)
    plt.close(fig)


def figure_temperature(results):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharex=True)
    for ax, key, title in (
        (axes[0], "validity", "valid"),
        (axes[1], "novelty", "novel"),
    ):
        for representation, family in ex.CONFIGS:
            name = ex.config_name(representation, family)
            runs = np.array(
                [
                    [
                        100
                        * results["temperature"][name, s]["rows"][str(t)]["metrics"][
                            key
                        ]
                        for t in ex.TEMPERATURES
                    ]
                    for s in ex.SEEDS
                ]
            )
            ax.plot(
                ex.TEMPERATURES,
                runs.mean(axis=0),
                marker="o",
                color=COLORS[name],
                label=label(representation, family),
            )
            ax.fill_between(
                ex.TEMPERATURES,
                runs.min(axis=0),
                runs.max(axis=0),
                color=COLORS[name],
                alpha=0.15,
            )
        ax.set_xlabel("sampling temperature")
        ax.set_ylim(0, 105)
        ax.set_title(f"{title} samples, %")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "temperature.png", dpi=DPI)
    plt.close(fig)


def figure_steps(results):
    keys = [
        ("validity", "valid"),
        ("novelty", "novel"),
        ("valid_distinct_new", "valid, distinct, new"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    rows = {s: results["steps"][s]["rows"] for s in ex.SEEDS}
    for ax, (key, title) in zip(axes, keys, strict=True):
        diffusion = np.array(
            [
                [100 * r["metrics"][key] for r in rows[s] if r["family"] == "diffusion"]
                for s in ex.SEEDS
            ]
        )
        ar = [
            100 * r["metrics"][key]
            for s in ex.SEEDS
            for r in rows[s]
            if r["family"] == "autoregressive"
        ]
        ax.plot(ex.STEP_COUNTS, diffusion.mean(axis=0), marker="o", label="diffusion")
        ax.fill_between(
            ex.STEP_COUNTS, diffusion.min(axis=0), diffusion.max(axis=0), alpha=0.2
        )
        ax.axhline(np.mean(ar), color="k", linestyle="--", label="autoregressive")
        ax.set_xscale("log", base=2)
        ax.set_xticks(ex.STEP_COUNTS, [str(t) for t in ex.STEP_COUNTS])
        ax.set_xlabel("network calls")
        ax.set_ylim(90, 101)
        ax.set_title(f"{title} samples, % (axis from 90)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "steps.png", dpi=DPI)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = load_results()
    figure_e1(results)
    figure_temperature(results)
    figure_steps(results)
    for path in sorted(OUT.glob("*.png")):
        print(path, path.stat().st_size)


if __name__ == "__main__":
    main()
