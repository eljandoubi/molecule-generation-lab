"""Train the models of E1: four configurations and three seeds, resumable."""

import argparse
import json
import platform
from pathlib import Path

import torch

from molecule_generation import experiment as ex
from molecule_generation.files import atomic, readable, write_json
from molecule_generation.generation import nll_draws
from molecule_generation.models import count_parameters
from molecule_generation.train import fit

EVAL_MOLECULES = 500
EVAL_DRAWS = 4
EVAL_SEED = 12345


def run_name(representation: str, family: str, seed: int) -> str:
    return f"{ex.config_name(representation, family)}_seed{seed}"


def train_one(corpus, representation, family, seed, peak_lr, steps):
    vocab_size = len(corpus.vocabs[representation])
    val = corpus.tensor(representation, "val")[:EVAL_MOLECULES]
    model = ex.build_model(family, vocab_size, seed)

    def evaluate(current):
        return float(nll_draws(family, current, val, EVAL_DRAWS, EVAL_SEED).mean())

    result = fit(
        model,
        ex.loss_function(family),
        corpus.tensor(representation, "train"),
        steps=steps,
        batch_size=ex.BATCH_SIZE,
        seed=seed,
        peak_lr=peak_lr,
        evaluate=evaluate,
        eval_every=200,
        log=print,
    )
    result.update(
        {
            "configuration": ex.config_name(representation, family),
            "representation": representation,
            "family": family,
            "seed": seed,
            "peak_lr": peak_lr,
            "steps": steps,
            "batch_size": ex.BATCH_SIZE,
            "parameters": count_parameters(model),
            "validation_molecules": EVAL_MOLECULES,
            "validation_draws": EVAL_DRAWS,
            "threads": torch.get_num_threads(),
            "torch": torch.__version__,
            "python": platform.python_version(),
        }
    )
    return model, result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(ex.SEEDS))
    parser.add_argument("--steps", type=int, default=ex.STEPS)
    parser.add_argument("--checkpoints", type=Path, default=ex.ROOT / "checkpoints")
    args = parser.parse_args()
    torch.set_num_threads(4)
    chosen = json.loads((ex.ROOT / "results" / "pilot_lr.json").read_text())["chosen"]
    corpus = ex.load_corpus()
    out_dir = ex.ROOT / "results" / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoints.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for representation, family in ex.CONFIGS:
            name = run_name(representation, family, seed)
            record, weights = out_dir / f"{name}.json", args.checkpoints / f"{name}.pt"
            if readable(record) and readable(weights):
                print(f"skip {name}", flush=True)
                continue
            print(f"train {name} lr {chosen[family]}", flush=True)
            model, result = train_one(
                corpus, representation, family, seed, chosen[family], args.steps
            )
            with atomic(weights) as partial:
                torch.save(model.state_dict(), partial)
            write_json(record, result)
            print(record, flush=True)


if __name__ == "__main__":
    main()
