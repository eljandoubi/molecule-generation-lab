"""Count the parameters of the four configurations from the real vocabulary sizes."""

import json

from molecule_generation.experiment import (
    CONFIGS,
    LENGTH,
    ROOT,
    build_model,
    config_name,
)
from molecule_generation.files import write_json
from molecule_generation.models import count_parameters


def main() -> None:
    stats = json.loads((ROOT / "results" / "data_subset.json").read_text())
    sizes = stats["vocabulary_size"]
    counts = {
        config_name(r, f): count_parameters(build_model(f, sizes[r], seed=0))
        for r, f in CONFIGS
    }
    spread = (max(counts.values()) - min(counts.values())) / min(counts.values())
    result = {
        "vocabulary_size": sizes,
        "positions": LENGTH,
        "parameters": counts,
        "largest_over_smallest_minus_one": round(spread, 5),
    }
    out = ROOT / "results" / "model_sizes.json"
    write_json(out, result)
    print(json.dumps(result, indent=2))
    print(out)


if __name__ == "__main__":
    main()
