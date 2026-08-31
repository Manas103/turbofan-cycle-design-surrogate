"""Independent correctness check on the cycle model itself, in the same
spirit as the sibling repo's closed-form ideal-Brayton reference oracle
and options-pricing-greeks-engine's closed-form Black-Scholes cross-check:
a completely independent formula, not a re-run of the model under test,
that the model must agree with in a well-defined limiting case.

Limiting case: no bypass (bpr -> 0, a pure turbojet), a fan that does
nothing (fpr -> 1), and ideal (loss-free) components (eta_comp = eta_turb
= 1). In that limit the turbofan cycle in turbofan_cycle.py degenerates
to the textbook single-spool ideal Brayton cycle, whose thermal
efficiency has the closed form

    eta_ideal = 1 - opr ** (-(gamma - 1) / gamma)

This is the same closed form the sibling repo uses, arrived at
independently here from the general turbofan model's own limiting
behavior rather than copied, and it is intentionally the one case where
the fan and bypass machinery this repo adds beyond the sibling's model
should wash out completely, which is exactly what makes it a meaningful
check on the *new* parts of this cycle model (the fan/HPC power split and
the turbine-work-balance inversion) and not just a restatement of the
sibling's own oracle.
"""

import numpy as np

from cycle_model.constants import GAMMA
from cycle_model.turbofan_cycle import evaluate_cycle

EXP = (GAMMA - 1.0) / GAMMA


def ideal_brayton_efficiency(opr):
    """Closed-form air-standard ideal Brayton cycle thermal efficiency."""
    opr = np.asarray(opr, dtype=float)
    return 1.0 - np.power(opr, -EXP)


def model_thermal_efficiency_turbojet_limit(opr, t4, bpr=1e-6, fpr=1.0 + 1e-9):
    """Runs the actual turbofan cycle model (evaluate_cycle, the same
    function the OpenMDAO component calls) at the turbojet/ideal limit
    and returns its thermal_efficiency output, for comparison against
    ideal_brayton_efficiency(opr).
    """
    r = evaluate_cycle(
        opr=opr, fpr=fpr, bpr=bpr, t4=t4, eta_comp=1.0, eta_turb=1.0,
    )
    return r["thermal_efficiency"]
