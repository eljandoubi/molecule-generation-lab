"""E3, claim S1: what the parsers make of random token strings."""

import json
import platform

import rdkit
import selfies

from molecule_generation import experiment as ex
from molecule_generation.robustness import count_outcomes, random_strings
from molecule_generation.tokenizers import SPECIALS


def main() -> None:
    corpus = ex.load_corpus()
    low, high = ex.ROBUSTNESS_TOKENS
    result = {
        "strings": ex.ROBUSTNESS_STRINGS,
        "tokens_per_string": [low, high],
        "seed": ex.ROBUSTNESS_SEED,
        "versions": {
            "python": platform.python_version(),
            "rdkit": rdkit.__version__,
            "selfies": selfies.__version__,
        },
        "selfies_semantic_constraints": selfies.get_semantic_constraints(),
    }
    for representation in ex.REPRESENTATIONS:
        itos = corpus.vocabs[representation].itos
        alphabet = [token for token in itos if token not in SPECIALS]
        strings = random_strings(
            alphabet, ex.ROBUSTNESS_STRINGS, low, high, ex.ROBUSTNESS_SEED
        )
        counts = count_outcomes(representation, strings)
        counts["alphabet_size"] = len(alphabet)
        counts["share_valid"] = counts["valid"] / counts["strings"]
        result[representation] = counts
        print(representation, counts, flush=True)
    out = ex.ROOT / "results" / "selfies_robustness.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
