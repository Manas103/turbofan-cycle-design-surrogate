"""Benchmarks real wall-clock time for the trained surrogate to screen
100,000 candidate design points (a single batched PyTorch forward pass)
against real wall-clock time for the actual OpenMDAO solver evaluating the
same 100,000 points one at a time (the only way OpenMDAO's Problem.run_model
evaluates a design point: it has no native batched-array evaluation mode,
so "the solver" always means N sequential single-point runs).

Usage:
    python -m bench.speed [--n-solver-timed 2000]

100,000 real OpenMDAO single-point evaluations at roughly 2ms each (see
docs/doe_generation_log.txt: 2.0973 ms/case for the training DOE, run
through the identical DOEDriver + Problem machinery this benchmark also
uses) would take on the order of 3.5 minutes; that is a small enough
multiple of a genuinely-timed subset that this benchmark actually runs
all 100,000 solver evaluations for real rather than extrapolating from a
smaller sample, and says so plainly below.

Writes:
    docs/speed_benchmark.txt
"""

import argparse
import os
import time

import numpy as np
import openmdao.api as om
import torch

from cycle_model.constants import BOUNDS, INPUT_NAMES, OUTPUT_NAMES
from cycle_model.turbofan_cycle import TurbofanCycleGroup
from surrogate.train import Surrogate, standardize_apply

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(REPO_ROOT, "docs")
MODELS_DIR = os.path.join(REPO_ROOT, "models")

N_CANDIDATES = 100_000


def sample_candidates(n, seed=999):
    rng = np.random.RandomState(seed)
    cols = {}
    for name, (lo, hi) in BOUNDS.items():
        cols[name] = rng.uniform(lo, hi, size=n)
    return cols


def bench_surrogate(cols, n):
    ckpt = torch.load(os.path.join(MODELS_DIR, "surrogate.pt"), weights_only=False)
    model = Surrogate(hidden=ckpt["hidden"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    x = np.stack([cols[c] for c in ckpt["input_cols"]], axis=1)
    x_std = standardize_apply(x, ckpt["x_mean"], ckpt["x_std"])
    x_t = torch.tensor(x_std, dtype=torch.float32)

    t0 = time.perf_counter()
    with torch.no_grad():
        _ = model(x_t).numpy()
    elapsed = time.perf_counter() - t0
    return elapsed


def bench_solver_all(cols, n):
    """Runs the real OpenMDAO model n times, one design point per
    Problem.run_model() call, timed end to end. No DOEDriver/recorder
    overhead here (that machinery is for the DOE generation script); this
    is the plain per-point evaluation path a design-space screening loop
    would actually use."""
    prob = om.Problem(model=TurbofanCycleGroup())
    prob.setup()
    t0 = time.perf_counter()
    for i in range(n):
        for name in INPUT_NAMES:
            prob.set_val(name, cols[name][i])
        prob.run_model()
    elapsed = time.perf_counter() - t0
    return elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-solver-timed", type=int, default=N_CANDIDATES,
                         help="how many of the 100,000 points to actually run through the real solver; "
                              "default is all 100,000 (see module docstring for why that is affordable here)")
    args = parser.parse_args()

    os.makedirs(DOCS_DIR, exist_ok=True)
    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(msg)

    cols = sample_candidates(N_CANDIDATES)

    log(f"=== Surrogate: {N_CANDIDATES} candidates, one batched PyTorch forward pass ===")
    surrogate_elapsed = bench_surrogate(cols, N_CANDIDATES)
    log(f"surrogate elapsed: {surrogate_elapsed:.4f}s")

    n_solver = args.n_solver_timed
    log(f"\n=== Solver: {n_solver} candidates, real OpenMDAO Problem.run_model(), one call per point ===")
    solver_elapsed = bench_solver_all(cols, n_solver)
    log(f"solver elapsed ({n_solver} points): {solver_elapsed:.2f}s ({solver_elapsed/n_solver*1000:.4f} ms/point)")
    if n_solver < N_CANDIDATES:
        scaled = solver_elapsed / n_solver * N_CANDIDATES
        log(f"linear extrapolation to {N_CANDIDATES} points: {scaled:.2f}s "
            f"({scaled/60:.2f} min) -- EXTRAPOLATED, not directly measured at full scale")
        solver_full_scale = scaled
        extrapolated = True
    else:
        solver_full_scale = solver_elapsed
        extrapolated = False
        log(f"({N_CANDIDATES} points run for real, not extrapolated)")

    speedup = solver_full_scale / surrogate_elapsed
    log(f"\nspeedup (solver time at {N_CANDIDATES} points / surrogate time at {N_CANDIDATES} points): {speedup:.1f}x")
    log(f"surrogate: {surrogate_elapsed:.4f}s vs solver: {solver_full_scale:.2f}s "
        f"({solver_full_scale/60:.2f} min){' [extrapolated]' if extrapolated else ' [measured]'}")

    with open(os.path.join(DOCS_DIR, "speed_benchmark.txt"), "w") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
