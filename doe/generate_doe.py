"""Generates the training DOE (50,000 points) and a genuinely separate
held-out evaluation set (5,000 points), both via OpenMDAO's own
DOEDriver + LatinHypercubeGenerator, not a hand-rolled sampler.

Every point is a real call to TurbofanCycleGroup.compute() through
OpenMDAO's driver machinery (design vars set by the generator, model run,
outputs and design vars recorded by a SqliteRecorder attached to the
driver). Points that fail the physical feasibility check
(cycle_model.turbofan_cycle.is_feasible, applied after the fact to the
recorded design vars, exactly the same function the DOE rejects on) are
dropped; the actual counts before and after that drop are printed and
saved, not assumed to be exactly 50,000 / 5,000.

Usage:
    python -m doe.generate_doe
Writes:
    data/doe_dataset.csv       up to 50,000 feasible rows (design vars + outputs)
    data/heldout_dataset.csv   up to 5,000 feasible rows, disjoint seed
    docs/doe_generation_log.txt
"""

import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import openmdao.api as om

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cycle_model.constants import BOUNDS, INPUT_NAMES, OUTPUT_NAMES
from cycle_model.turbofan_cycle import TurbofanCycleGroup, is_feasible

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
DOCS_DIR = os.path.join(REPO_ROOT, "docs")


def run_doe(n_samples, seed, sql_path):
    """Runs an OpenMDAO DOEDriver Latin-hypercube sweep of n_samples
    points over BOUNDS and returns (elapsed_seconds, DataFrame of every
    recorded case's design vars + outputs, whether it produced exactly
    n_samples cases).
    """
    prob = om.Problem(model=TurbofanCycleGroup())
    prob.driver = om.DOEDriver(om.LatinHypercubeGenerator(samples=n_samples, seed=seed))
    for name, (lo, hi) in BOUNDS.items():
        prob.model.add_design_var(name, lower=lo, upper=hi)
    # DOEDriver requires at least one objective/constraint to be declared;
    # it is not optimized against, only recorded, since DOEDriver just
    # sweeps the generator's points and evaluates the model at each one.
    prob.model.add_objective("specific_thrust")

    if os.path.exists(sql_path):
        os.remove(sql_path)
    recorder = om.SqliteRecorder(sql_path)
    prob.driver.add_recorder(recorder)
    prob.driver.recording_options["includes"] = ["*"]

    prob.setup()
    t0 = time.perf_counter()
    prob.run_driver()
    elapsed = time.perf_counter() - t0
    prob.cleanup()

    cr = om.CaseReader(sql_path)
    case_ids = cr.list_cases("driver", out_stream=None)
    rows = []
    for cid in case_ids:
        case = cr.get_case(cid)
        row = {name: float(case.get_val(name)[0]) for name in INPUT_NAMES}
        for name in OUTPUT_NAMES:
            row[name] = float(case.get_val(name)[0])
        row["thermal_efficiency"] = float(case.get_val("thermal_efficiency")[0])
        row["t5"] = float(case.get_val("t5")[0])
        rows.append(row)
    df = pd.DataFrame(rows)
    return elapsed, df, len(case_ids) == n_samples


def feasibility_filter(df):
    ok = is_feasible(
        opr=df["opr"].values, fpr=df["fpr"].values, bpr=df["bpr"].values,
        t4=df["t4"].values, eta_comp=df["eta_comp"].values, eta_turb=df["eta_turb"].values,
    )
    return df.loc[ok].reset_index(drop=True), int((~ok).sum())


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(DOCS_DIR, exist_ok=True)
    log_lines = []

    def log(msg):
        print(msg)
        log_lines.append(msg)

    log("=== Training DOE: OpenMDAO DOEDriver + LatinHypercubeGenerator, target 50,000 points, seed=0 ===")
    sql_path = os.path.join(DATA_DIR, "_doe_train_raw.sql")
    elapsed, df, exact = run_doe(50000, seed=0, sql_path=sql_path)
    log(f"DOEDriver ran {len(df)} cases in {elapsed:.2f}s ({elapsed/len(df)*1000:.4f} ms/case); "
        f"requested exactly 50000: {exact}")
    df_feas, n_rejected = feasibility_filter(df)
    log(f"Feasibility filter (cycle_model.turbofan_cycle.is_feasible): "
        f"{n_rejected} of {len(df)} rejected, {len(df_feas)} kept for training/eval.")
    train_path = os.path.join(DATA_DIR, "doe_dataset.csv")
    df_feas.to_csv(train_path, index=False)
    log(f"Wrote {train_path} ({len(df_feas)} rows)")
    os.remove(sql_path)

    log("")
    log("=== Held-out DOE: OpenMDAO DOEDriver + LatinHypercubeGenerator, target 5,000 points, seed=12345 (disjoint from training seed) ===")
    sql_path2 = os.path.join(DATA_DIR, "_doe_heldout_raw.sql")
    # Request a small buffer above 5,000 so the post-feasibility-filter
    # count still reaches 5,000 even with the training set's observed
    # ~0.1-0.2% rejection rate; if it still falls short, the actual count
    # achieved is reported, not padded.
    n_request = 5100
    elapsed2, df2, exact2 = run_doe(n_request, seed=12345, sql_path=sql_path2)
    log(f"DOEDriver ran {len(df2)} cases in {elapsed2:.2f}s ({elapsed2/len(df2)*1000:.4f} ms/case); "
        f"requested exactly {n_request}: {exact2}")
    df2_feas, n_rejected2 = feasibility_filter(df2)
    log(f"Feasibility filter: {n_rejected2} of {len(df2)} rejected, {len(df2_feas)} kept.")
    if len(df2_feas) >= 5000:
        df2_final = df2_feas.iloc[:5000].reset_index(drop=True)
        log(f"Trimmed held-out set to exactly 5,000 rows (had {len(df2_feas)} feasible).")
    else:
        df2_final = df2_feas
        log(f"WARNING: fewer than 5,000 feasible held-out points achieved; reporting actual count {len(df2_final)}.")
    heldout_path = os.path.join(DATA_DIR, "heldout_dataset.csv")
    df2_final.to_csv(heldout_path, index=False)
    log(f"Wrote {heldout_path} ({len(df2_final)} rows)")
    os.remove(sql_path2)

    log("")
    log(f"SUMMARY: training_raw_evaluations={len(df)} training_feasible_rows={len(df_feas)} "
        f"heldout_raw_evaluations={len(df2)} heldout_feasible_rows={len(df2_final)}")

    with open(os.path.join(DOCS_DIR, "doe_generation_log.txt"), "w") as f:
        f.write("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()
