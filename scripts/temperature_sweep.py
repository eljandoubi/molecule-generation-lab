"""S3: validity and novelty against the sampling temperature, 2,000 samples each."""

import argparse
import json
import os
import time
from pathlib import Path

import torch

from molecule_generation import experiment as ex
from molecule_generation.files import readable, write_json
from molecule_generation.generation import draw_samples, strings_of
from molecule_generation.metrics import sample_metrics

# The tau = 1 row is the first 2,000 samples of E1, already measured there.
NEW_TEMPERATURES = tuple(t for t in ex.TEMPERATURES if t != 1.0)


def sweep_run(corpus, reference, representation, family, seed, weights, e1):
    vocab = corpus.vocabs[representation]
    model = ex.load_model(family, len(vocab), seed, weights)
    rows = {"1.0": {"metrics": e1["first_2000"], "seconds": None}}
    for temperature in NEW_TEMPERATURES:
        started = time.perf_counter()
        samples = draw_samples(
            family,
            model,
            ex.SWEEP_SAMPLES,
            ex.LENGTH,
            steps=ex.DIFFUSION_STEPS,
            temperature=temperature,
            seed=ex.SAMPLING_SEED + seed,
        )
        seconds = time.perf_counter() - started
        texts = strings_of(samples, vocab)
        metrics = sample_metrics(
            texts,
            representation,
            reference,
            diversity_n=ex.DIVERSITY_SAMPLES,
            seed=seed,
        )
        rows[str(temperature)] = {"metrics": metrics, "seconds": seconds}
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(ex.SEEDS))
    parser.add_argument("--checkpoints", type=Path, default=ex.ROOT / "checkpoints")
    args = parser.parse_args()
    torch.set_num_threads(4)
    corpus = ex.load_corpus()
    reference = ex.reference_of(corpus)
    out_dir = ex.ROOT / "results" / "temperature"
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for representation, family in ex.CONFIGS:
            name = f"{ex.config_name(representation, family)}_seed{seed}"
            out = out_dir / f"{name}.json"
            if readable(out):
                print(f"skip {name}", flush=True)
                continue
            e1 = json.loads((ex.ROOT / "results" / "e1" / f"{name}.json").read_text())
            print(f"sweep {name}", flush=True)
            rows = sweep_run(
                corpus,
                reference,
                representation,
                family,
                seed,
                args.checkpoints / f"{name}.pt",
                e1,
            )
            record = {
                "configuration": ex.config_name(representation, family),
                "seed": seed,
                "samples": ex.SWEEP_SAMPLES,
                "diffusion_steps": ex.DIFFUSION_STEPS
                if family == "diffusion"
                else None,
                "rows": rows,
                "loadavg_end": list(os.getloadavg()),
            }
            write_json(out, record)
            print(out, flush=True)


if __name__ == "__main__":
    main()
