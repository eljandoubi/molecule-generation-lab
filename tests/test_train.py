import numpy as np
import pytest
import torch
from torch import nn

from molecule_generation import autoregressive, diffusion
from molecule_generation.models import Transformer
from molecule_generation.train import (
    batch_indices,
    fit,
    learning_rate,
    make_optimizer,
    peak_memory_mb,
    window_means,
)


def test_batch_indices_repeat_for_a_seed_and_differ_between_seeds():
    a = batch_indices(1000, 64, 30, seed=3)
    assert a.shape == (30, 64)
    assert np.array_equal(a, batch_indices(1000, 64, 30, seed=3))
    assert not np.array_equal(a, batch_indices(1000, 64, 30, seed=4))


def test_a_pass_uses_each_row_at_most_once_and_drops_the_partial_batch():
    # 10 rows and batches of 3: a pass has 3 full batches (9 distinct rows).
    rows = batch_indices(10, 3, 7, seed=0)
    for first in (0, 3):
        block = rows[first : first + 3].ravel()
        assert len(set(block.tolist())) == 9
    assert rows.min() >= 0 and rows.max() < 10


def test_the_run_of_1200_steps_is_two_passes():
    rows = batch_indices(50_000, 64, 1200, seed=0)
    per_pass = 50_000 // 64
    assert per_pass == 781
    assert len(set(rows[:per_pass].ravel().tolist())) == per_pass * 64
    assert rows.shape == (1200, 64)


def test_learning_rate_has_the_hand_computed_values():
    peak, warmup, total = 1.0, 4, 13
    rates = [learning_rate(s, peak, warmup, total) for s in range(total)]
    assert rates[0] == pytest.approx(0.25)
    assert rates[3] == pytest.approx(1.0)
    assert rates[4] == pytest.approx(1.0)
    # Halfway through the decay: 0.1 + 0.9 * 0.5 * (1 + cos(pi / 2)) = 0.55.
    assert rates[8] == pytest.approx(0.55)
    assert rates[12] == pytest.approx(0.1)
    assert all(a >= b for a, b in zip(rates[3:], rates[4:], strict=False))


def test_optimizer_decays_matrices_and_embeddings_only():
    model = Transformer(8, 6, causal=True, d_model=16, n_layers=1, n_heads=2, d_ff=32)
    optimizer = make_optimizer(model, 1e-3)
    decayed, plain = optimizer.param_groups
    assert decayed["weight_decay"] == 0.01 and plain["weight_decay"] == 0.0
    assert all(p.ndim >= 2 for p in decayed["params"])
    assert all(p.ndim < 2 for p in plain["params"])
    assert len(decayed["params"]) + len(plain["params"]) == len(
        list(model.parameters())
    )
    assert optimizer.param_groups[0]["betas"] == (0.9, 0.98)


def test_window_means_keep_a_short_last_block():
    assert window_means([1.0, 2.0, 3.0, 4.0, 5.0], window=2) == [1.5, 3.5, 5.0]


def test_peak_memory_is_a_positive_number_of_megabytes():
    assert 10 < peak_memory_mb() < 100_000


def _regression(seed: int):
    torch.manual_seed(seed)
    x = torch.linspace(-1, 1, 200)
    data = torch.stack([x, 3 * x], dim=1)
    model = nn.Linear(1, 1)

    def loss(model, batch, generator):
        return ((model(batch[:, :1]) - batch[:, 1:]) ** 2).mean()

    return model, loss, data


def test_fit_recovers_a_linear_map_and_reports_its_evaluations():
    model, loss, data = _regression(0)
    seen = []
    result = fit(
        model,
        loss,
        data,
        steps=300,
        batch_size=20,
        seed=0,
        peak_lr=0.05,
        warmup=10,
        evaluate=lambda m: seen.append(1) or 0.5,
        eval_every=100,
    )
    assert result["final_train_loss"] < 0.02
    assert [e["step"] for e in result["evaluations"]] == [100, 200, 300]
    assert len(seen) == 3
    assert len(result["train_loss_window_means"]) == 300 // result["window"]
    assert result["seconds"] > 0 and len(result["loadavg_end"]) == 3


def test_fit_is_reproducible_from_the_seed():
    runs = []
    for _ in range(2):
        model, loss, data = _regression(1)
        runs.append(
            fit(model, loss, data, steps=40, batch_size=20, seed=5, peak_lr=0.02)
        )
    assert runs[0]["train_loss_window_means"] == runs[1]["train_loss_window_means"]


def _toy_corpus(n: int = 192):
    # Three sequences over the tokens 4 to 7, an end token and padding.
    rows = [[4, 5, 6, 2, 0, 0], [5, 4, 7, 6, 2, 0], [7, 7, 4, 2, 0, 0]]
    return torch.tensor([rows[i % 3] for i in range(n)])


def _tiny(causal: bool) -> Transformer:
    torch.manual_seed(0)
    return Transformer(8, 6, causal, d_model=32, n_layers=2, n_heads=2, d_ff=64)


def test_autoregressive_model_learns_a_three_sequence_language():
    data = _toy_corpus()
    model = _tiny(causal=True)
    result = fit(
        model,
        lambda m, x, g: autoregressive.loss(m, x),
        data,
        steps=150,
        batch_size=32,
        seed=0,
        peak_lr=3e-3,
        warmup=10,
    )
    # Three equally likely sequences: ln 3 nats over 13 / 3 tokens on average is
    # 0.253 nats per token, against ln 5 = 1.61 for an untrained model.
    assert result["final_train_loss"] < 0.35


def test_diffusion_model_learns_a_three_sequence_language():
    data = _toy_corpus()
    model = _tiny(causal=False)
    untrained = diffusion.loss(model, data, torch.Generator().manual_seed(0)).item()
    result = fit(
        model,
        diffusion.loss,
        data,
        steps=200,
        batch_size=32,
        seed=0,
        peak_lr=3e-3,
        warmup=10,
    )
    assert result["final_train_loss"] < 0.25 * untrained
