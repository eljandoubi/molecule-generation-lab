"""Split the diffusion bound of the test set between real and padding positions."""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from molecule_generation import experiment as ex
from molecule_generation.diffusion import nelbo_parts
from molecule_generation.files import readable, write_json, write_npy
from molecule_generation.generation import SAMPLE_CHUNK
from molecule_generation.tokenizers import PAD_ID


def split_bound(model, x, seed, draws=ex.NLL_DRAWS, chunk=SAMPLE_CHUNK):
    """Per-molecule bound over the real positions and over the padding positions."""
    generator = torch.Generator().manual_seed(seed)
    parts = []
    with torch.no_grad():
        for start in range(0, len(x), chunk):
            piece = x[start : start + chunk]
            parts.append(nelbo_parts(model, piece, generator, piece != PAD_ID, draws))
    return torch.cat(parts, dim=1)


def summarize(parts, tokens, stored):
    """The shares and the per-position values, and the distance to the E1 bound."""
    real, padding = (parts[0].numpy(), parts[1].numpy())
    padded_positions = ex.LENGTH - tokens
    return {
        "molecules": len(tokens),
        "draws": ex.NLL_DRAWS,
        "positions": ex.LENGTH,
        "tokens_per_molecule": float(tokens.mean()),
        "padded_positions_per_molecule": float(padded_positions.mean()),
        "bound_per_molecule": float((real + padding).mean()),
        "real_per_molecule": float(real.mean()),
        "padding_per_molecule": float(padding.mean()),
        "padding_share": float(padding.sum() / (real + padding).sum()),
        "real_per_token": float(real.sum() / tokens.sum()),
        "padding_per_padded_position": float(padding.sum() / padded_positions.sum()),
        "largest_difference_to_e1": float(np.abs(real + padding - stored).max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(ex.SEEDS))
    parser.add_argument("--checkpoints", type=Path, default=ex.ROOT / "checkpoints")
    args = parser.parse_args()
    torch.set_num_threads(4)
    corpus = ex.load_corpus()
    out_dir = ex.ROOT / "results" / "padding"
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for representation in ex.REPRESENTATIONS:
            name = f"{ex.config_name(representation, 'diffusion')}_seed{seed}"
            record_path, parts_path = out_dir / f"{name}.json", out_dir / f"{name}.npy"
            if readable(record_path) and readable(parts_path):
                print(f"skip {name}", flush=True)
                continue
            print(f"split {name}", flush=True)
            test = corpus.tensor(representation, "test")
            model = ex.load_model(
                "diffusion",
                len(corpus.vocabs[representation]),
                seed,
                args.checkpoints / f"{name}.pt",
            )
            started = time.perf_counter()
            parts = split_bound(model, test, ex.NLL_SEED + seed)
            stored = np.load(ex.ROOT / "results" / "nll" / f"{name}.npy")
            record = {
                "configuration": ex.config_name(representation, "diffusion"),
                "representation": representation,
                "seed": seed,
                **summarize(parts, ex.token_counts(test), stored),
                "seconds": time.perf_counter() - started,
                "loadavg_end": list(os.getloadavg()),
            }
            write_npy(parts_path, parts.numpy().astype(np.float32))
            write_json(record_path, record)
            print(record_path, record["padding_share"], flush=True)


if __name__ == "__main__":
    main()
