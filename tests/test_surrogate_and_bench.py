"""Tests on the surrogate training/eval harness and the benchmark harness,
run against small synthetic slices so the suite stays fast; the real
49,897/5,000-row numbers are produced by surrogate/train.py and
bench/speed.py directly and reported in the README, not re-derived here."""

import numpy as np
import pandas as pd
import torch

from surrogate.train import Surrogate, standardize_apply, standardize_fit


def test_standardize_round_trip():
    x = np.array([[1.0, 100.0], [2.0, 200.0], [3.0, 300.0]])
    mean, std = standardize_fit(x)
    z = standardize_apply(x, mean, std)
    assert abs(z.mean(axis=0)[0]) < 1e-9
    assert abs(z.std(axis=0)[0] - 1.0) < 1e-6


def test_surrogate_forward_shape():
    model = Surrogate(n_in=6, n_out=2, hidden=8)
    x = torch.zeros((10, 6))
    y = model(x)
    assert y.shape == (10, 2)


def test_surrogate_trains_down_on_a_tiny_linear_problem():
    """Sanity check that the training loop actually reduces loss (catches
    a broken optimizer wiring, not a numerical-accuracy claim)."""
    torch.manual_seed(0)
    x = torch.randn(200, 6)
    true_w = torch.randn(6, 2)
    y = x @ true_w

    model = Surrogate(n_in=6, n_out=2, hidden=32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.MSELoss()

    with torch.no_grad():
        initial_loss = loss_fn(model(x), y).item()
    for _ in range(200):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        final_loss = loss_fn(model(x), y).item()
    assert final_loss < initial_loss * 0.1


def test_bench_sample_candidates_stays_in_bounds():
    from bench.speed import sample_candidates
    from cycle_model.constants import BOUNDS

    cols = sample_candidates(1000, seed=0)
    for name, (lo, hi) in BOUNDS.items():
        assert cols[name].min() >= lo
        assert cols[name].max() <= hi
