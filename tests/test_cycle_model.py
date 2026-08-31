"""Reference-oracle and invariant tests on the turbofan cycle model itself."""

import numpy as np
import pytest

from cycle_model.constants import BOUNDS
from cycle_model.reference_oracle import ideal_brayton_efficiency, model_thermal_efficiency_turbojet_limit
from cycle_model.turbofan_cycle import TurbofanCycleGroup, evaluate_cycle, is_feasible


def test_reference_oracle_turbojet_limit_matches_closed_form():
    """At the turbojet/ideal limit (bpr->0, fpr->1, eta_comp=eta_turb=1), the
    general turbofan model's thermal efficiency must match the independent
    closed-form ideal-Brayton formula to within floating-point precision."""
    opr_grid = np.linspace(BOUNDS["opr"][0], BOUNDS["opr"][1], 9)
    t4_grid = np.linspace(BOUNDS["t4"][0], BOUNDS["t4"][1], 5)
    max_abs_diff = 0.0
    for opr in opr_grid:
        for t4 in t4_grid:
            model_eta = model_thermal_efficiency_turbojet_limit(opr, t4)
            oracle_eta = ideal_brayton_efficiency(opr)
            max_abs_diff = max(max_abs_diff, abs(float(model_eta) - float(oracle_eta)))
    assert max_abs_diff < 1e-6, f"max abs diff {max_abs_diff} exceeds tolerance"


def test_shaft_power_balance_conservation():
    """Independent conservation check, not a re-run of the model under
    test: the turbine's actual specific work (recovered from t4 - t5) must
    equal, to floating-point precision, the fan-plus-HPC demand the model
    used to compute t5 in the first place. This exercises exactly the new
    machinery this repo adds beyond the sibling repo's single-spool model
    (the fan/HPC power split feeding a single turbine)."""
    rng = np.random.RandomState(0)
    n = 500
    opr = rng.uniform(*BOUNDS["opr"], n)
    fpr = rng.uniform(*BOUNDS["fpr"], n)
    bpr = rng.uniform(*BOUNDS["bpr"], n)
    t4 = rng.uniform(*BOUNDS["t4"], n)
    eta_comp = rng.uniform(*BOUNDS["eta_comp"], n)
    eta_turb = rng.uniform(*BOUNDS["eta_turb"], n)

    r = evaluate_cycle(opr, fpr, bpr, t4, eta_comp, eta_turb)
    from cycle_model.constants import CP

    turbine_work_from_t5 = CP * (t4 - r["t5"])
    demanded_work = r["w_fan_total"] / r["mc"] + r["w_hpc_per_core"]
    max_abs_diff = np.max(np.abs(turbine_work_from_t5 - demanded_work))
    assert max_abs_diff < 1e-6


def test_is_feasible_rejects_known_infeasible_corner():
    """A high bypass ratio paired with a high overall pressure ratio and a
    low turbine inlet temperature makes the core stream's turbine work
    demand (fan work, spread over a small core mass fraction, plus HPC
    work) exceed what the flow has enthalpy to give at that t4; is_feasible
    must reject it (found by the random 200,000-point scan documented in
    the README Findings, not guessed at the envelope's raw corners, which
    turn out almost all feasible: see the note there)."""
    ok = is_feasible(opr=36.197241188189366, fpr=1.7738157977194862, bpr=11.469040326911731,
                      t4=1506.4602270316248, eta_comp=0.9084921013619335, eta_turb=0.9172178512720829)
    assert not bool(np.asarray(ok).reshape(-1)[0])


def test_is_feasible_accepts_a_mid_envelope_point():
    ok = is_feasible(opr=28.0, fpr=1.5, bpr=7.0, t4=1750.0, eta_comp=0.89, eta_turb=0.91)
    assert bool(np.asarray(ok).reshape(-1)[0])


def test_openmdao_component_matches_pure_function():
    """The OpenMDAO ExplicitComponent must reproduce evaluate_cycle()
    exactly, since generate_doe.py and this test both rely on that
    equivalence."""
    import openmdao.api as om

    prob = om.Problem(model=TurbofanCycleGroup())
    prob.setup()
    prob.set_val("opr", 25.0)
    prob.set_val("fpr", 1.5)
    prob.set_val("bpr", 6.0)
    prob.set_val("t4", 1700.0)
    prob.set_val("eta_comp", 0.88)
    prob.set_val("eta_turb", 0.90)
    prob.run_model()

    r = evaluate_cycle(25.0, 1.5, 6.0, 1700.0, 0.88, 0.90)
    assert abs(float(prob.get_val("specific_thrust")[0]) - float(r["specific_thrust"])) < 1e-9
    assert abs(float(prob.get_val("tsfc")[0]) - float(r["tsfc"])) < 1e-9
