"""Tests on the DOE generation module (not a re-run of the 50K sweep;
these exercise the feasibility filter and the driver plumbing on small,
fast samples)."""

import numpy as np

from cycle_model.constants import BOUNDS
from doe.generate_doe import feasibility_filter, run_doe


def test_run_doe_produces_requested_case_count_on_small_sample():
    elapsed, df, exact = run_doe(n_samples=50, seed=1, sql_path="data/_test_doe.sql")
    assert exact is True
    assert len(df) == 50
    for name in BOUNDS:
        assert name in df.columns
    import os
    if os.path.exists("data/_test_doe.sql"):
        os.remove("data/_test_doe.sql")


def test_feasibility_filter_drops_only_infeasible_rows():
    import pandas as pd

    df = pd.DataFrame({
        "opr": [36.197241188189366, 25.0], "fpr": [1.7738157977194862, 1.5], "bpr": [11.469040326911731, 6.0],
        "t4": [1506.4602270316248, 1700.0], "eta_comp": [0.9084921013619335, 0.88],
        "eta_turb": [0.9172178512720829, 0.90],
    })
    kept, n_rejected = feasibility_filter(df)
    assert n_rejected == 1
    assert len(kept) == 1
    assert kept.iloc[0]["t4"] == 1700.0
