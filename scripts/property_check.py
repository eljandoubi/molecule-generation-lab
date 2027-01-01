"""Compare the logP and qed columns of the file with RDKit on 1,000 molecules."""

import json

import pandas as pd

from molecule_generation import experiment as ex
from molecule_generation.chem import crippen_logp, parse_molecule, qed_score
from molecule_generation.data import load_zinc, subset_order
from molecule_generation.files import write_json
from molecule_generation.stats import agreement

TOLERANCE = 0.01


def main() -> None:
    path = ex.ROOT / "data" / "zinc250k.csv"
    frame = pd.read_csv(path, keep_default_na=False)
    raw = load_zinc(path)
    rows = subset_order(len(raw), ex.SUBSET_SEED)[: ex.PROPERTY_ROWS]
    mols = [parse_molecule(raw[i]) for i in rows]
    result = {
        "rows": ex.PROPERTY_ROWS,
        "selection": "the first rows of the seeded order of the subset draw",
        "versions": ex.library_versions(["rdkit"]),
        "logp": agreement(
            frame["logP"].to_numpy()[rows], [crippen_logp(m) for m in mols], TOLERANCE
        ),
        "qed": agreement(
            frame["qed"].to_numpy()[rows], [qed_score(m) for m in mols], TOLERANCE
        ),
    }
    out = ex.ROOT / "results" / "property_check.json"
    write_json(out, result)
    print(json.dumps(result, indent=2))
    print(out)


if __name__ == "__main__":
    main()
