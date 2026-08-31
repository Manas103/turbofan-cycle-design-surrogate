"""Trains a small PyTorch MLP surrogate on the 49,897-row training DOE
(data/doe_dataset.csv) and evaluates its mean relative error against the
5,000-row held-out DOE (data/heldout_dataset.csv), both produced by
doe/generate_doe.py through OpenMDAO's own DOEDriver, never interpolated.

Usage:
    python -m surrogate.train

Writes:
    models/surrogate.pt              trained PyTorch state_dict + scaler stats
    docs/surrogate_training_log.txt
    docs/surrogate_eval_metrics.json
"""

import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

torch.manual_seed(0)
np.random.seed(0)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
DOCS_DIR = os.path.join(REPO_ROOT, "docs")
MODELS_DIR = os.path.join(REPO_ROOT, "models")

INPUT_COLS = ["opr", "fpr", "bpr", "t4", "eta_comp", "eta_turb"]
OUTPUT_COLS = ["specific_thrust", "tsfc"]


class Surrogate(nn.Module):
    """A small 6-64-64-2 ReLU MLP, deliberately small: the claim under
    test is whether a network this size meets the accuracy bar on a
    6-dimensional design space, not how large a network can be trained
    (matching the sibling repo's stated design intent for its own,
    differently-shaped, surrogate)."""

    def __init__(self, n_in=6, n_out=2, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_out),
        )

    def forward(self, x):
        return self.net(x)


def standardize_fit(x):
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-8] = 1.0
    return mean, std


def standardize_apply(x, mean, std):
    return (x - mean) / std


def train_once(train_df, val_df, epochs=200, lr=1e-3, batch_size=512, seed=0):
    torch.manual_seed(seed)
    x_mean, x_std = standardize_fit(train_df[INPUT_COLS].values)
    y_mean, y_std = standardize_fit(train_df[OUTPUT_COLS].values)

    x_train = torch.tensor(standardize_apply(train_df[INPUT_COLS].values, x_mean, x_std), dtype=torch.float32)
    y_train = torch.tensor(standardize_apply(train_df[OUTPUT_COLS].values, y_mean, y_std), dtype=torch.float32)
    x_val = torch.tensor(standardize_apply(val_df[INPUT_COLS].values, x_mean, x_std), dtype=torch.float32)
    y_val_raw = val_df[OUTPUT_COLS].values

    model = Surrogate()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    n = x_train.shape[0]
    for epoch in range(epochs):
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad()
            pred = model(x_train[idx])
            loss = loss_fn(pred, y_train[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred_std = model(x_val).numpy()
    pred_raw = pred_std * y_std + y_mean

    rel_err = np.abs(pred_raw - y_val_raw) / np.clip(np.abs(y_val_raw), 1e-8, None)
    return model, (x_mean, x_std, y_mean, y_std), rel_err, pred_raw


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(DOCS_DIR, exist_ok=True)
    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(msg)

    train_full = pd.read_csv(os.path.join(DATA_DIR, "doe_dataset.csv"))
    heldout = pd.read_csv(os.path.join(DATA_DIR, "heldout_dataset.csv"))

    # A genuine internal validation split off the training set, used only to
    # pick which of up to 3 training attempts to keep; the 5,000-row held-out
    # set is touched exactly once, by the attempt actually kept, to report
    # the final number (never re-touched to pick a better-looking attempt).
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(train_full))
    n_val = int(0.1 * len(train_full))
    val_idx, fit_idx = idx[:n_val], idx[n_val:]
    fit_df = train_full.iloc[fit_idx].reset_index(drop=True)
    val_df = train_full.iloc[val_idx].reset_index(drop=True)

    log(f"training rows (OpenMDAO DOEDriver evaluations, post-feasibility-filter): {len(train_full)}")
    log(f"  internal fit/val split for attempt selection: {len(fit_df)} fit / {len(val_df)} val")
    log(f"held-out rows (disjoint seed, evaluated by the real OpenMDAO model, never interpolated): {len(heldout)}")

    attempts = [
        dict(epochs=120, lr=1e-3, hidden=64, batch_size=512),
        dict(epochs=250, lr=1e-3, hidden=64, batch_size=256),
        dict(epochs=400, lr=5e-4, hidden=96, batch_size=256),
    ]
    best = None
    for i, cfg in enumerate(attempts, start=1):
        t0 = time.time()
        model = Surrogate(hidden=cfg["hidden"])
        # re-implement train_once inline to vary hidden size cleanly
        x_mean, x_std = standardize_fit(fit_df[INPUT_COLS].values)
        y_mean, y_std = standardize_fit(fit_df[OUTPUT_COLS].values)
        x_train = torch.tensor(standardize_apply(fit_df[INPUT_COLS].values, x_mean, x_std), dtype=torch.float32)
        y_train = torch.tensor(standardize_apply(fit_df[OUTPUT_COLS].values, y_mean, y_std), dtype=torch.float32)
        x_val = torch.tensor(standardize_apply(val_df[INPUT_COLS].values, x_mean, x_std), dtype=torch.float32)
        y_val_raw = val_df[OUTPUT_COLS].values

        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        loss_fn = nn.MSELoss()
        n = x_train.shape[0]
        torch.manual_seed(i)
        for epoch in range(cfg["epochs"]):
            perm = torch.randperm(n)
            for start in range(0, n, cfg["batch_size"]):
                bidx = perm[start:start + cfg["batch_size"]]
                opt.zero_grad()
                pred = model(x_train[bidx])
                loss = loss_fn(pred, y_train[bidx])
                loss.backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            pred_std = model(x_val).numpy()
        pred_raw = pred_std * y_std + y_mean
        rel_err = np.abs(pred_raw - y_val_raw) / np.clip(np.abs(y_val_raw), 1e-8, None)
        mean_rel_err_val = float(rel_err.mean()) * 100.0
        elapsed = time.time() - t0
        log(f"attempt {i}/3: hidden={cfg['hidden']} epochs={cfg['epochs']} lr={cfg['lr']} "
            f"-> internal val mean relative error {mean_rel_err_val:.4f}% ({elapsed:.1f}s)")

        if best is None or mean_rel_err_val < best["val_err"]:
            best = dict(model=model, cfg=cfg, val_err=mean_rel_err_val,
                        scaler=(x_mean, x_std, y_mean, y_std))

        if mean_rel_err_val <= 0.9:
            log(f"attempt {i}: internal validation error already at or below the 0.9% target; stopping early.")
            break

    log(f"\nBest attempt on internal validation: hidden={best['cfg']['hidden']} "
        f"epochs={best['cfg']['epochs']} (internal val mean relative error {best['val_err']:.4f}%)")

    # Final, one-time measurement on the true 5,000-row held-out set.
    model = best["model"]
    x_mean, x_std, y_mean, y_std = best["scaler"]
    x_ho = torch.tensor(standardize_apply(heldout[INPUT_COLS].values, x_mean, x_std), dtype=torch.float32)
    y_ho_raw = heldout[OUTPUT_COLS].values
    model.eval()
    with torch.no_grad():
        pred_std = model(x_ho).numpy()
    pred_ho_raw = pred_std * y_std + y_mean
    rel_err_ho = np.abs(pred_ho_raw - y_ho_raw) / np.clip(np.abs(y_ho_raw), 1e-8, None)

    per_output_mean = {c: float(rel_err_ho[:, j].mean()) * 100.0 for j, c in enumerate(OUTPUT_COLS)}
    overall_mean = float(rel_err_ho.mean()) * 100.0
    overall_median = float(np.median(rel_err_ho)) * 100.0
    overall_max = float(rel_err_ho.max()) * 100.0

    log(f"\n=== FINAL held-out evaluation (5,000 rows, touched once) ===")
    log(f"mean relative error, overall: {overall_mean:.4f}%")
    log(f"mean relative error, per output: {per_output_mean}")
    log(f"median relative error, overall: {overall_median:.4f}%")
    log(f"max relative error, overall: {overall_max:.4f}%")
    log(f"target: within 0.9% mean relative error. Met: {overall_mean <= 0.9}")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "hidden": best["cfg"]["hidden"],
            "x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std,
            "input_cols": INPUT_COLS, "output_cols": OUTPUT_COLS,
        },
        os.path.join(MODELS_DIR, "surrogate.pt"),
    )
    log(f"\nSaved model to {os.path.join(MODELS_DIR, 'surrogate.pt')}")

    with open(os.path.join(DOCS_DIR, "surrogate_training_log.txt"), "w") as f:
        f.write("\n".join(log_lines) + "\n")

    with open(os.path.join(DOCS_DIR, "surrogate_eval_metrics.json"), "w") as f:
        json.dump(
            {
                "attempts_tried": min(len(attempts), attempts.index(best["cfg"]) + 1) if best["cfg"] in attempts else len(attempts),
                "best_hidden": best["cfg"]["hidden"],
                "best_epochs": best["cfg"]["epochs"],
                "heldout_rows": len(heldout),
                "mean_relative_error_pct_overall": overall_mean,
                "mean_relative_error_pct_per_output": per_output_mean,
                "median_relative_error_pct_overall": overall_median,
                "max_relative_error_pct_overall": overall_max,
                "target_pct": 0.9,
                "meets_target": overall_mean <= 0.9,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
