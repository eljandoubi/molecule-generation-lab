import pytest
import torch

from molecule_generation.models import Transformer, count_parameters

SMALL = dict(vocab_size=12, length=8, d_model=16, n_layers=2, n_heads=2, d_ff=32)


def make(causal: bool) -> Transformer:
    torch.manual_seed(0)
    return Transformer(causal=causal, **SMALL).eval()


def test_causal_logits_do_not_depend_on_later_tokens():
    model = make(causal=True)
    ids = torch.randint(0, 12, (3, 8))
    changed = ids.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % 12
    with torch.no_grad():
        before, after = model(ids), model(changed)
    assert torch.allclose(before[:, :5], after[:, :5], atol=1e-6)
    assert not torch.allclose(before[:, 5:], after[:, 5:], atol=1e-6)


def test_bidirectional_logits_do_depend_on_later_tokens():
    model = make(causal=False)
    ids = torch.randint(0, 12, (3, 8))
    changed = ids.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % 12
    with torch.no_grad():
        before, after = model(ids), model(changed)
    assert not torch.allclose(before[:, :5], after[:, :5], atol=1e-6)


def test_cached_steps_give_the_logits_of_the_full_forward_pass():
    model = make(causal=True)
    ids = torch.randint(0, 12, (3, 8))
    past = None
    rows = []
    with torch.no_grad():
        full = model(ids)
        for position in range(8):
            logits, past = model.step(ids[:, position : position + 1], past, position)
            rows.append(logits[:, 0])
    assert torch.allclose(torch.stack(rows, dim=1), full, atol=1e-5)


def test_a_cached_causal_step_refuses_several_new_tokens():
    # The attention of a cached step has no mask, so two new tokens would see
    # each other; only the bidirectional model may take a block at once.
    model = make(causal=True)
    ids = torch.randint(0, 12, (3, 8))
    with torch.no_grad():
        _, past = model.step(ids[:, :4])
        with pytest.raises(ValueError, match="one token at a time"):
            model.step(ids[:, 4:6], past, start=4)
        logits, _ = model.step(ids[:, 4:5], past, start=4)
    assert logits.shape == (3, 1, 12)
    open_model = make(causal=False)
    with torch.no_grad():
        _, past = open_model.step(ids[:, :4])
        logits, _ = open_model.step(ids[:, 4:6], past, start=4)
    assert logits.shape == (3, 2, 12)


def test_parameter_count_follows_the_architecture():
    # One block: qkv, attention output, the two feed-forward layers, two layer norms.
    block = (16 * 48 + 48) + (16 * 16 + 16) + (16 * 32 + 32) + (32 * 16 + 16) + 2 * 32
    # Two blocks, token and position tables (tied output), final layer norm.
    expected = 2 * block + (12 + 8) * 16 + 2 * 16
    assert count_parameters(make(causal=True)) == expected == 4800


def test_the_chosen_size_is_about_half_a_million_parameters():
    model = Transformer(vocab_size=60, length=57, causal=True)
    # One block is 27,936 + 9,312 + 74,208 + 384 = 111,840 parameters.
    assert count_parameters(model) == 4 * 111_840 + (60 + 57) * 96 + 2 * 96


def test_the_two_families_differ_only_in_the_mask():
    torch.manual_seed(0)
    causal = Transformer(causal=True, **SMALL)
    torch.manual_seed(0)
    open_ = Transformer(causal=False, **SMALL)
    assert count_parameters(causal) == count_parameters(open_)
    pairs = zip(causal.state_dict().values(), open_.state_dict().values(), strict=True)
    assert all(torch.equal(a, b) for a, b in pairs)
