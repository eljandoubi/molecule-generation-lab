"""Choose the peak learning rate of each family with 300-step SMILES runs."""

import json
import platform

import torch

from molecule_generation import experiment as ex
from molecule_generation.files import write_json
from molecule_generation.generation import nll_draws, summarize_draws
from molecule_generation.train import fit

PILOT_VALIDATION = 1_000
EVAL_MOLECULES = 500
EVAL_DRAWS = 4
FINAL_DRAWS = 8
EVAL_SEED = 12345


def validation_nll(family, model, x, draws):
    """Mean per-molecule NLL in nats and its Monte Carlo SE on the rows of x."""
    mean, standard_error = summarize_draws(
        nll_draws(family, model, x, draws, EVAL_SEED)
    )
    return float(mean.mean()), standard_error


def run_pilot(corpus, family, rate):
    vocab_size = len(corpus.vocabs["smiles"])
    val = corpus.tensor("smiles", "val")
    model = ex.build_model(family, vocab_size, ex.PILOT_SEED)
    result = fit(
        model,
        ex.loss_function(family),
        corpus.tensor("smiles", "train"),
        steps=ex.PILOT_STEPS,
        batch_size=ex.BATCH_SIZE,
        seed=ex.PILOT_SEED,
        peak_lr=rate,
        evaluate=lambda m: validation_nll(family, m, val[:EVAL_MOLECULES], EVAL_DRAWS)[
            0
        ],
        eval_every=100,
        log=print,
    )
    final, standard_error = validation_nll(
        family, model, val[:PILOT_VALIDATION], FINAL_DRAWS
    )
    return {
        "family": family,
        "peak_lr": rate,
        "validation_nll_per_molecule": round(final, 4),
        "monte_carlo_se": round(standard_error, 4),
        "seconds": round(result["seconds"], 1),
        "seconds_per_step": round(result["seconds"] / ex.PILOT_STEPS, 4),
        "loadavg_end": [round(x, 2) for x in result["loadavg_end"]],
        "max_rss_mb": round(result["max_rss_mb"]),
        "final_train_loss": round(result["final_train_loss"], 4),
        "evaluations_on_500": [
            {"step": e["step"], "value": round(e["value"], 3)}
            for e in result["evaluations"]
        ],
    }


def main() -> None:
    torch.set_num_threads(4)
    corpus = ex.load_corpus()
    runs = []
    for family in ex.FAMILIES:
        for rate in ex.PILOT_RATES:
            print(f"pilot {family} lr {rate}", flush=True)
            runs.append(run_pilot(corpus, family, rate))
    chosen = {}
    for family in ex.FAMILIES:
        own = [r for r in runs if r["family"] == family]
        best = min(own, key=lambda r: (r["validation_nll_per_molecule"], r["peak_lr"]))
        chosen[family] = best["peak_lr"]
    result = {
        "steps": ex.PILOT_STEPS,
        "seed": ex.PILOT_SEED,
        "representation": "smiles",
        "batch_size": ex.BATCH_SIZE,
        "rule": "lowest validation NLL per molecule on the first 1,000 validation"
        " molecules, the smaller rate on a tie",
        "runs": runs,
        "chosen": chosen,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
    }
    out = ex.ROOT / "results" / "pilot_lr.json"
    write_json(out, result)
    print(json.dumps(chosen))
    print(out)


if __name__ == "__main__":
    main()
