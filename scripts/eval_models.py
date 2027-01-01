"""E1: sample from every trained model and measure the samples and the likelihood."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from molecule_generation import experiment as ex
from molecule_generation.files import readable, write_json, write_npy
from molecule_generation.generation import (
    draw_samples,
    nll_draws,
    strings_of,
    summarize_draws,
)
from molecule_generation.metrics import sample_metrics
from molecule_generation.robustness import count_outcomes
from molecule_generation.train import peak_memory_mb


def likelihood(corpus, model, representation, family, seed):
    test = corpus.tensor(representation, "test")
    draws = 1 if family == "autoregressive" else ex.NLL_DRAWS
    started = time.perf_counter()
    estimates = nll_draws(family, model, test, draws, ex.NLL_SEED + seed)
    per_molecule, mc_se = summarize_draws(estimates)
    tokens = ex.token_counts(test)
    record = {
        "molecules": len(test),
        "draws": draws,
        "mean_nll_per_molecule": float(per_molecule.mean()),
        "nll_per_token": float(per_molecule.sum() / tokens.sum()),
        "monte_carlo_se_per_molecule": mc_se,
        "mean_tokens_per_molecule": float(tokens.mean()),
        "seconds": time.perf_counter() - started,
    }
    return record, per_molecule.numpy().astype(np.float32)


def evaluate_run(corpus, reference, representation, family, seed, weights):
    vocab = corpus.vocabs[representation]
    model = ex.load_model(family, len(vocab), seed, weights)
    started = time.perf_counter()
    samples = draw_samples(
        family,
        model,
        ex.SAMPLES,
        ex.LENGTH,
        steps=ex.DIFFUSION_STEPS,
        temperature=1.0,
        seed=ex.SAMPLING_SEED + seed,
    )
    sampling_seconds = time.perf_counter() - started
    texts = strings_of(samples, vocab)
    options = {"diversity_n": ex.DIVERSITY_SAMPLES, "seed": seed}
    nll, per_molecule = likelihood(corpus, model, representation, family, seed)
    record = {
        "configuration": ex.config_name(representation, family),
        "representation": representation,
        "family": family,
        "seed": seed,
        "samples": ex.SAMPLES,
        "temperature": 1.0,
        "diffusion_steps": ex.DIFFUSION_STEPS if family == "diffusion" else None,
        "sampling_seed": ex.SAMPLING_SEED + seed,
        "sampling_seconds": sampling_seconds,
        "metrics": sample_metrics(texts, representation, reference, **options),
        "first_2000": sample_metrics(
            texts[: ex.SWEEP_SAMPLES], representation, reference, **options
        ),
        "outcomes": count_outcomes(representation, texts),
        "nll": nll,
        "loadavg_end": list(os.getloadavg()),
        "max_rss_mb": peak_memory_mb(),
    }
    return record, per_molecule


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(ex.SEEDS))
    parser.add_argument("--checkpoints", type=Path, default=ex.ROOT / "checkpoints")
    args = parser.parse_args()
    torch.set_num_threads(4)
    corpus = ex.load_corpus()
    reference = ex.reference_of(corpus)
    out_dir = ex.ROOT / "results" / "e1"
    nll_dir = ex.ROOT / "results" / "nll"
    out_dir.mkdir(parents=True, exist_ok=True)
    nll_dir.mkdir(parents=True, exist_ok=True)
    for representation in ex.REPRESENTATIONS:
        tokens = ex.token_counts(corpus.tensor(representation, "test"))
        tokens_path = nll_dir / f"tokens_{representation}.npy"
        write_npy(tokens_path, tokens.astype(np.int16))
        print(tokens_path, flush=True)
    for seed in args.seeds:
        for representation, family in ex.CONFIGS:
            name = f"{ex.config_name(representation, family)}_seed{seed}"
            record_path = out_dir / f"{name}.json"
            nll_path = nll_dir / f"{name}.npy"
            if readable(record_path) and readable(nll_path):
                print(f"skip {name}", flush=True)
                continue
            print(f"evaluate {name}", flush=True)
            record, per_molecule = evaluate_run(
                corpus,
                reference,
                representation,
                family,
                seed,
                args.checkpoints / f"{name}.pt",
            )
            write_npy(nll_path, per_molecule)
            write_json(record_path, record)
            print(record_path, record["metrics"]["validity"], flush=True)


if __name__ == "__main__":
    main()
