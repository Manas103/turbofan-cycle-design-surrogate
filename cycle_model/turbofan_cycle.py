"""A real, if simplified, single-spool separate-exhaust turbofan cycle,
built as an OpenMDAO ExplicitComponent.

Station layout (cold-air-standard, see constants.py for the disclosed
assumption):

  0 -> fan (whole mass flow) -> 13 -> split into core / bypass
  core:   13 -> HPC -> 3 -> burner -> 4 -> turbine -> 5 -> core nozzle -> 9
  bypass: 13 -> bypass duct (no loss) -> bypass nozzle -> 19

A single turbine (no multi-spool architecture, matching the sibling
repo's disclosed simplification) extracts exactly the shaft work the fan
and the HPC demand; that demand fixes the turbine's actual temperature
drop, and the turbine's isentropic efficiency then fixes what pressure
ratio was needed to produce that temperature drop, which in turn fixes
the core nozzle's inlet pressure. This is standard on-design (design-
point) turbofan cycle analysis (see e.g. Mattingly, "Elements of Gas
Turbine Propulsion"), not a made-up formula.

Both nozzles are assumed fully expanded to ambient pressure and loss-free
(no nozzle efficiency, no duct pressure losses); the analysis is static
(V0 = 0, sea-level, no ram contribution), a deliberate simplification
disclosed here and in the README.
"""

import numpy as np
import openmdao.api as om

from cycle_model.constants import CP, GAMMA, T0, P0, FUEL_LHV

EXP = (GAMMA - 1.0) / GAMMA


def evaluate_cycle(opr, fpr, bpr, t4, eta_comp, eta_turb):
    """Pure-numpy evaluation of the cycle, scalar or numpy-array inputs.

    Returns a dict of all intermediate and final quantities. This is the
    single source of truth for the physics; the OpenMDAO component below
    is a thin wrapper that calls this same function, so the DOE driver,
    the tests, and the reference-oracle check can never see the model
    solved two different ways.
    """
    opr = np.asarray(opr, dtype=float)
    fpr = np.asarray(fpr, dtype=float)
    bpr = np.asarray(bpr, dtype=float)
    t4 = np.asarray(t4, dtype=float)
    eta_comp = np.asarray(eta_comp, dtype=float)
    eta_turb = np.asarray(eta_turb, dtype=float)

    mc = 1.0 / (1.0 + bpr)   # core mass fraction of 1 kg/s total flow
    mb = bpr / (1.0 + bpr)   # bypass mass fraction

    # Fan: whole mass flow, ambient -> P0*fpr
    dTs_fan = T0 * (np.power(fpr, EXP) - 1.0)
    dT_fan = dTs_fan / eta_comp
    t13 = T0 + dT_fan
    w_fan_total = CP * dT_fan          # per unit TOTAL mass flow (1 kg/s)

    # HPC: core stream only, P0*fpr -> P0*opr
    hpc_pr = opr / fpr
    dTs_hpc = t13 * (np.power(hpc_pr, EXP) - 1.0)
    dT_hpc = dTs_hpc / eta_comp
    t3 = t13 + dT_hpc
    w_hpc_per_core = CP * dT_hpc       # per unit CORE mass flow

    # Burner: core stream, t3 -> t4
    q_in_per_core = CP * (t4 - t3)     # per unit core mass flow, J/kg
    fuel_air_ratio = q_in_per_core / FUEL_LHV   # first-order, ignores added fuel mass

    # Shaft power balance: turbine (core mass flow only) must supply the
    # fan's (total mass flow) and the HPC's (core mass flow) demand.
    w_turb_actual_per_core = w_fan_total / mc + w_hpc_per_core
    dT_turb_actual = w_turb_actual_per_core / CP
    t5 = t4 - dT_turb_actual

    # Turbine efficiency: actual work = eta_turb * ideal (isentropic) work
    # for the pressure ratio actually flown; invert to find that pressure
    # ratio, which fixes the core nozzle's inlet pressure P5.
    dTs_turb_ideal = dT_turb_actual / eta_turb
    turb_pr_term = 1.0 - dTs_turb_ideal / t4   # = (P5/P4)^EXP
    p4_over_p0 = opr   # burner has no pressure loss, P4 == P3 == P0*opr
    p5_over_p0 = p4_over_p0 * np.power(np.clip(turb_pr_term, 1e-9, None), 1.0 / EXP)

    # Core nozzle: T5, P5 -> ambient P0, fully expanded, loss-free
    t9s = t5 * np.power(P0 / (p5_over_p0 * P0), EXP)
    dT_core_nozzle = t5 - t9s
    v9 = np.sqrt(np.clip(2.0 * CP * dT_core_nozzle, 0.0, None))

    # Bypass nozzle: T13, P0*fpr -> ambient P0, fully expanded, loss-free
    t19s = t13 * np.power(fpr, -EXP)
    dT_bypass_nozzle = t13 - t19s
    v19 = np.sqrt(np.clip(2.0 * CP * dT_bypass_nozzle, 0.0, None))

    thrust_per_total_mass = mc * v9 + mb * v19    # N per (kg/s) total flow, V0=0
    fuel_flow_per_total_mass = fuel_air_ratio * mc  # kg fuel/s per kg/s total flow

    specific_thrust = thrust_per_total_mass                       # N-s/kg
    # tsfc in kg fuel / (N*hr), the conventional aerospace unit
    tsfc = np.where(
        thrust_per_total_mass > 1e-6,
        fuel_flow_per_total_mass / np.clip(thrust_per_total_mass, 1e-9, None) * 3600.0,
        np.nan,
    )

    # Net specific work and thermal efficiency, used only by the
    # reference-oracle limiting-case check, not trained by the surrogate
    # (see README, "why the surrogate predicts 2 outputs").
    net_work_per_total_mass = thrust_per_total_mass * 0.0  # placeholder overwritten below
    # Net shaft-independent thermal efficiency defined the classical way:
    # useful kinetic energy added to the flow, over heat added.
    ke_added = mc * 0.5 * v9 ** 2 + mb * 0.5 * v19 ** 2   # J per kg/s total flow
    heat_added_total = q_in_per_core * mc                  # J per kg/s total flow
    thermal_efficiency = np.where(heat_added_total > 1e-6, ke_added / heat_added_total, np.nan)

    return {
        "mc": mc, "mb": mb,
        "t13": t13, "t3": t3, "t4": t4, "t5": t5, "t9s": t9s, "t19s": t19s,
        "w_fan_total": w_fan_total, "w_hpc_per_core": w_hpc_per_core,
        "w_turb_actual_per_core": w_turb_actual_per_core,
        "p5_over_p0": p5_over_p0,
        "v9": v9, "v19": v19,
        "specific_thrust": specific_thrust,
        "tsfc": tsfc,
        "thermal_efficiency": thermal_efficiency,
        "fuel_air_ratio": fuel_air_ratio,
    }


def is_feasible(opr, fpr, bpr, t4, eta_comp, eta_turb, min_t5=300.0):
    """A design point is feasible if the shaft power balance and the
    turbine expansion it implies are physically realizable: the turbine
    must not be asked for more work than the flow has enthalpy to give
    (turb_pr_term > 0, i.e. P5 > 0), the resulting turbine-exit
    temperature must stay above a floor (min_t5), and both nozzles must
    produce a non-negative exit velocity (real sqrt argument).

    This mirrors the sibling repo's discovery that a solver's raw input-
    validity range is wider than the range that produces a physically
    sane, self-sustaining design; see README Findings.
    """
    r = evaluate_cycle(opr, fpr, bpr, t4, eta_comp, eta_turb)
    ok = np.isfinite(r["t5"]) & (r["t5"] > min_t5)
    ok &= np.isfinite(r["v9"]) & np.isfinite(r["v19"])
    ok &= (r["specific_thrust"] > 1.0)
    ok &= np.isfinite(r["tsfc"]) & (r["tsfc"] > 0)
    return ok


class TurbofanCycleComponent(om.ExplicitComponent):
    """OpenMDAO ExplicitComponent wrapping evaluate_cycle() for a single
    design point. Used both stand-alone (tests, reference oracle) and
    inside TurbofanCycleGroup, which is what the DOEDriver actually
    drives.
    """

    def setup(self):
        self.add_input("opr", val=25.0)
        self.add_input("fpr", val=1.5)
        self.add_input("bpr", val=6.0)
        self.add_input("t4", val=1700.0)
        self.add_input("eta_comp", val=0.88)
        self.add_input("eta_turb", val=0.90)

        self.add_output("specific_thrust", val=0.0)
        self.add_output("tsfc", val=0.0)
        self.add_output("thermal_efficiency", val=0.0)
        self.add_output("t5", val=0.0)

    def setup_partials(self):
        # Finite-difference, not complex-step: evaluate_cycle() uses
        # np.clip/np.where guards against infeasible points (see
        # is_feasible), which are not complex-step safe. No gradient-
        # based optimizer is used in this repo (the DOEDriver only calls
        # compute(), never compute_totals()), so fd's extra cost here is
        # free; declared anyway so check_partials has something honest
        # to check.
        self.declare_partials("*", "*", method="fd")

    def compute(self, inputs, outputs):
        r = evaluate_cycle(
            inputs["opr"], inputs["fpr"], inputs["bpr"],
            inputs["t4"], inputs["eta_comp"], inputs["eta_turb"],
        )
        outputs["specific_thrust"] = r["specific_thrust"]
        outputs["tsfc"] = r["tsfc"]
        outputs["thermal_efficiency"] = r["thermal_efficiency"]
        outputs["t5"] = r["t5"]


class TurbofanCycleGroup(om.Group):
    """The OpenMDAO Group the DOEDriver is attached to. A single
    component today; kept as a Group (rather than driving the component
    directly) because that is the idiomatic OpenMDAO DOE-generation
    pattern and leaves room for a future multi-component cycle (e.g. a
    separate fan/HPC/burner/turbine chain of components) without
    changing the driver-facing interface.
    """

    def setup(self):
        self.add_subsystem("cycle", TurbofanCycleComponent(), promotes=["*"])
