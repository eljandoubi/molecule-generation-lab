"""Draw the fixed subset from the ZINC250k file and describe it."""

import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import rdkit
import selfies
import torch

from molecule_generation.data import (
    build_vocabulary,
    draw_subset,
    load_zinc,
    subset_order,
    write_subset,
)
from molecule_generation.tokenizers import tokenize

ROOT = Path(__file__).resolve().parents[1]
SEED = 0
SIZES = (50_000, 5_000, 5_000)
CAP = 56


def length_summary(entries, representation):
    lengths = np.array(
        [len(tokenize(representation, getattr(e, representation))) for e in entries]
    )
    return {
        "mean": round(float(lengths.mean()), 2),
        "p50": int(np.percentile(lengths, 50)),
        "p95": int(np.percentile(lengths, 95)),
        "max": int(lengths.max()),
    }


def main() -> None:
    raw = load_zinc(ROOT / "data" / "zinc250k.csv")
    started = time.time()
    subset = draw_subset(
        raw,
        subset_order(len(raw), SEED),
        SIZES,
        CAP,
        on_progress=lambda n, k: print(f"processed {n} kept {k}", flush=True),
    )
    write_subset(subset, ROOT / "data" / "subset.csv")
    stats = subset.stats
    processed = stats["processed"]
    result = {
        "seed": SEED,
        "token_cap": CAP,
        "rows_in_file": len(raw),
        "sizes": {
            "train": len(subset.train),
            "val": len(subset.val),
            "test": len(subset.test),
        },
        "counts": stats,
        "share_dropped_of_processed": {
            "smiles": round(stats["long_smiles"] / processed, 5),
            "selfies": round(stats["long_selfies"] / processed, 5),
            "either": round(stats["long_union"] / processed, 5),
        },
        "vocabulary_size": {
            r: len(build_vocabulary(subset.train, r)) for r in ("smiles", "selfies")
        },
        "train_token_lengths": {
            r: length_summary(subset.train, r) for r in ("smiles", "selfies")
        },
        "seconds": round(time.time() - started),
        "loadavg": os.getloadavg(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "rdkit": rdkit.__version__,
            "selfies": selfies.__version__,
            "torch": torch.__version__,
        },
    }
    out = ROOT / "results" / "data_subset.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
