import json

from molecule_generation.experiment import LENGTH, ROOT, build_model
from molecule_generation.models import count_parameters


def _count(vocab_size: int) -> int:
    # One block: qkv 96 * 288 + 288, output 96 * 96 + 96, two norms 2 * 192,
    # feed-forward 96 * 384 + 384 and 384 * 96 + 96: 111,840 in all.
    block = (
        (96 * 288 + 288) + (96 * 96 + 96) + 2 * 192 + (96 * 384 + 384 + 384 * 96 + 96)
    )
    assert block == 111_840
    return 4 * block + (vocab_size + LENGTH) * 96 + 192


def test_parameter_count_matches_the_hand_calculation():
    assert _count(54) == 458_208
    assert _count(90) == 461_664
    for family in ("autoregressive", "diffusion"):
        assert count_parameters(build_model(family, 54, seed=0)) == 458_208
        assert count_parameters(build_model(family, 90, seed=0)) == 461_664


def test_the_four_configurations_are_within_five_percent():
    stats = json.loads((ROOT / "results" / "data_subset.json").read_text())
    sizes = stats["vocabulary_size"]
    counts = [_count(sizes[r]) for r in ("smiles", "selfies")]
    assert max(counts) / min(counts) - 1 < 0.05
