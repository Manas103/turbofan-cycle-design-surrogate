"""Shared cold-air-standard constants and the design envelope.

Cold-air-standard assumption, disclosed honestly (matching the sibling
repo engine-cycle-trade-study-surrogate's disclosure of the same choice):
specific heat cp and the ratio of specific heats gamma are held constant
across the whole cycle, both streams, both compression and expansion.
No temperature-dependent gas properties, no bleed air, no turbine cooling
flow, no combustor or duct pressure losses, no mixed exhaust. This is what
makes the ideal-cycle limiting case (see reference_oracle.py) reduce, in
closed form, to the textbook air-standard Brayton efficiency, which is
what this repo uses as its independent correctness check.
"""

CP = 1005.0          # J/(kg*K), dry air, cold-air-standard
GAMMA = 1.4
R = CP * (GAMMA - 1.0) / GAMMA   # J/(kg*K), ideal-gas relation, ~287.14

T0 = 288.15           # K, ISA sea-level static ambient temperature
P0 = 101325.0         # Pa, ISA sea-level static ambient pressure

FUEL_LHV = 43.0e6      # J/kg, kerosene-like lower heating value, first-order

# Design envelope. Six named design inputs: overall pressure ratio, fan
# pressure ratio, bypass ratio, turbine inlet temperature, and the two
# component (compressor-family and turbine) isentropic efficiencies.
# This box, not the component's raw feasibility check, is what the DOE
# samples and the surrogate is trained and held-out on. See
# envelope.py:is_feasible for the physical rejection this box does not
# fully substitute for.
BOUNDS = {
    "opr": (15.0, 45.0),          # overall pressure ratio, fan*HPC combined
    "fpr": (1.3, 1.8),            # fan pressure ratio
    "bpr": (3.0, 12.0),           # bypass ratio, bypass mass flow / core mass flow
    "t4": (1500.0, 2000.0),       # K, turbine (burner exit) inlet temperature
    "eta_comp": (0.85, 0.92),     # isentropic efficiency shared by fan and HPC
    "eta_turb": (0.88, 0.94),     # isentropic efficiency of the single turbine
}

INPUT_NAMES = ["opr", "fpr", "bpr", "t4", "eta_comp", "eta_turb"]
OUTPUT_NAMES = ["specific_thrust", "tsfc"]
