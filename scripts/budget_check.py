"""Exploratory budget check: four configurations of seed 0 with four times the steps."""

import argparse
import json
from pathlib import Path

import torch

import eval_models
import train_models
from molecule_generation import experiment as ex
from molecule_generation.files import atomic, readable, write_json
from molecule_generation.generation import draw_samples, strings_of
from molecule_generation.metrics import sample_metrics

FACTOR = 4
SEED = 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=Path, default=ex.ROOT / "checkpoints")
    args = parser.parse_args()
    torch.set_num_threads(4)
    chosen = json.loads((ex.ROOT / "results" / "pilot_lr.json").read_text())["chosen"]
    corpus = ex.load_corpus()
    reference = ex.reference_of(corpus)
    out_dir = ex.ROOT / "results" / "budget"
    out_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    steps = FACTOR * ex.STEPS
    for representation, family in ex.CONFIGS:
        name = ex.config_name(representation, family)
        out = out_dir / f"{name}_seed{SEED}.json"
        if readable(out):
            print(f"skip {name}", flush=True)
            continue
        print(f"train {name} for {steps} steps", flush=True)
        model, run = train_models.train_one(
            corpus, representation, family, SEED, chosen[family], steps
        )
        with atomic(args.checkpoints / f"{name}_long_seed{SEED}.pt") as partial:
            torch.save(model.state_dict(), partial)
        samples = draw_samples(
            family,
            model,
            ex.SWEEP_SAMPLES,
            ex.LENGTH,
            steps=ex.DIFFUSION_STEPS,
            temperature=1.0,
            seed=ex.SAMPLING_SEED + SEED,
        )
        texts = strings_of(samples, corpus.vocabs[representation])
        metrics = sample_metrics(
            texts,
            representation,
            reference,
            diversity_n=ex.DIVERSITY_SAMPLES,
            seed=SEED,
        )
        nll, _ = eval_models.likelihood(corpus, model, representation, family, SEED)
        record = {
            "configuration": name,
            "seed": SEED,
            "steps": steps,
            "factor": FACTOR,
            "peak_lr": chosen[family],
            "samples": ex.SWEEP_SAMPLES,
            "train": {
                k: run[k]
                for k in (
                    "seconds",
                    "final_train_loss",
                    "max_rss_mb",
                    "loadavg_end",
                    "evaluations",
                )
            },
            "metrics": metrics,
            "nll": nll,
        }
        write_json(out, record)
        print(out, metrics["validity"], nll["nll_per_token"], flush=True)


if __name__ == "__main__":
    main()
