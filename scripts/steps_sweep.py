"""E2: sample quality of the best diffusion configuration against its network calls."""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from molecule_generation import experiment as ex
from molecule_generation.files import readable, write_json
from molecule_generation.generation import (
    autoregressive_calls,
    draw_samples,
    strings_of,
)
from molecule_generation.metrics import sample_metrics
from molecule_generation.stats import mean_std


def e1_record(configuration: str, seed: int) -> dict:
    path = ex.ROOT / "results" / "e1" / f"{configuration}_seed{seed}.json"
    return json.loads(path.read_text())


def best_representation() -> tuple[str, dict]:
    """The representation of the diffusion model with the best share of good samples."""
    means = {}
    for representation in ex.REPRESENTATIONS:
        name = ex.config_name(representation, "diffusion")
        shares = [e1_record(name, s)["metrics"]["valid_distinct_new"] for s in ex.SEEDS]
        means[representation] = mean_std(shares)[0]
    return max(means, key=means.get), means


def timed_metrics(corpus, reference, representation, family, model, seed, steps):
    started = time.perf_counter()
    samples = draw_samples(
        family,
        model,
        ex.SWEEP_SAMPLES,
        ex.LENGTH,
        steps=steps,
        temperature=1.0,
        seed=ex.SAMPLING_SEED + seed,
    )
    seconds = time.perf_counter() - started
    texts = strings_of(samples, corpus.vocabs[representation])
    metrics = sample_metrics(
        texts, representation, reference, diversity_n=ex.DIVERSITY_SAMPLES, seed=seed
    )
    calls = autoregressive_calls(samples) if family == "autoregressive" else None
    return metrics, seconds, calls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(ex.SEEDS))
    parser.add_argument("--checkpoints", type=Path, default=ex.ROOT / "checkpoints")
    args = parser.parse_args()
    torch.set_num_threads(4)
    representation, means = best_representation()
    print("selected", representation, means, flush=True)
    corpus = ex.load_corpus()
    reference = ex.reference_of(corpus)
    vocab_size = len(corpus.vocabs[representation])
    out_dir = ex.ROOT / "results" / "steps"
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        out = out_dir / f"seed{seed}.json"
        if readable(out):
            print(f"skip seed {seed}", flush=True)
            continue
        rows = []
        for family, counts in (
            ("autoregressive", [None]),
            ("diffusion", ex.STEP_COUNTS),
        ):
            name = f"{ex.config_name(representation, family)}_seed{seed}"
            model = ex.load_model(
                family, vocab_size, seed, args.checkpoints / f"{name}.pt"
            )
            reference_run = e1_record(ex.config_name(representation, family), seed)
            for steps in counts:
                print(f"seed {seed} {family} steps {steps}", flush=True)
                metrics, seconds, calls = timed_metrics(
                    corpus, reference, representation, family, model, seed, steps
                )
                same_as_e1 = None
                if steps in (None, ex.DIFFUSION_STEPS):
                    same_as_e1 = metrics == reference_run["first_2000"]
                rows.append(
                    {
                        "family": family,
                        "network_calls": ex.LENGTH if steps is None else steps,
                        "calls_per_chunk": calls,
                        "seconds_for_2000": seconds,
                        "metrics": metrics,
                        "same_as_e1_first_2000": same_as_e1,
                    }
                )
        record = {
            "seed": seed,
            "representation": representation,
            "selection_means": means,
            "samples": ex.SWEEP_SAMPLES,
            "rows": rows,
            "loadavg_end": list(os.getloadavg()),
        }
        write_json(out, record)
        print(out, flush=True)


if __name__ == "__main__":
    main()
