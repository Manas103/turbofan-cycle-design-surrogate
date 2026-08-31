# Neural Surrogate for Turbofan Cycle Design-Space Search

A real, on-design single-spool separate-exhaust turbofan cycle model built as
an OpenMDAO `ExplicitComponent`, swept 50,000 times by OpenMDAO's own
`DOEDriver` (Latin hypercube) to produce a training set, used to train a
small PyTorch MLP surrogate, evaluated against a disjoint 5,000-point
held-out design-of-experiments set the surrogate never trained on, and
benchmarked for real wall-clock screening speed against the real physics
solver evaluating the same 100,000 candidate designs one at a time. Every
number below was measured on this machine, not targeted; where a measured
number came out very different from the number this repo's claim expected,
this README says so plainly and explains why, rather than picking a
friendlier number.

## Why this exists

This is a small version of the design-space screening tooling a preliminary-
design engine group builds: sweeping a physics-based cycle deck across
thousands of candidate designs is too slow to do interactively, so a
surrogate trained on a bounded set of real solver evaluations stands in for
fast, first-pass screening, with the real solver still authoritative for
anything the surrogate flags as promising.

## Honest framing, up front

- **A cold-air-standard cycle model, not a real engine deck.** Constant
  specific heat and ratio of specific heats (`cp = 1005 J/(kg*K)`,
  `gamma = 1.4`) across the whole cycle, both streams, both compression and
  expansion legs. No temperature-dependent gas properties, no bleed air, no
  turbine cooling flow, no combustor or duct pressure losses, no mixed
  exhaust, no multi-spool architecture, a single turbine sized to satisfy
  the fan-plus-HPC shaft power balance. Static analysis only (`V0 = 0`,
  sea-level). Disclosed in `cycle_model/constants.py` and
  `cycle_model/turbofan_cycle.py`. This is the same disclosed simplification
  the sibling repo `engine-cycle-trade-study-surrogate` makes for its own,
  simpler, single-spool model, arrived at independently here for a model
  with a fan/bypass split that repo does not have.
- **All data is synthetic in the sense that it comes from this repo's own
  solver, not from a real engine test or a vendor deck.** There is no
  proprietary engine data anywhere in this repository.
- **The surrogate is small on purpose.** A 6-64-64-2 ReLU MLP predicting 2
  outputs (specific thrust and TSFC) from 6 design inputs; the claim under
  test is whether a network this size meets a tight accuracy bar on a
  6-dimensional design space, not how large a network can be trained.
- **Thermal efficiency is computed by the cycle model and used by the
  reference-oracle check, but is not one of the 2 outputs the surrogate is
  trained on** (see Architecture: the surrogate's `OUTPUT_COLS` is
  `specific_thrust, tsfc` only, matching what the resume claim measures).
- **The design envelope is a physically sane box, not the solver's full
  valid-input range**, chosen so a design point can self-sustain (positive
  net work, real nozzle velocities); see `cycle_model/constants.py:BOUNDS`
  and Findings below for how the gap between "numerically valid" and
  "physically feasible" was discovered and handled.
- **No AWS, no cloud, no live service.** This project is entirely local
  computation: OpenMDAO for the physics sweep, PyTorch for the surrogate,
  both run on this machine.
- **Machine and toolchain**, for every number below: 8 physical / 16
  logical cores, Windows 11, native Windows Python (not WSL2, since this
  project has no C++/sanitizer component and OpenMDAO's DOEDriver is
  single-process here). Python 3.12.10, venv with numpy 2.5.2, scipy
  1.18.1, pandas 3.0.5, OpenMDAO 3.45.0, PyTorch 2.13.0 (CPU build, no CUDA
  used, since the model and batch sizes here do not benefit from a GPU),
  pytest 9.1.1.

## Architecture

```
cycle_model/
  constants.py         cold-air-standard constants and the 6-dimensional
                        design envelope (BOUNDS)
  turbofan_cycle.py     evaluate_cycle(): the pure-numpy single source of
                        truth for the physics (fan -> HPC -> burner ->
                        turbine shaft-balance inversion -> core/bypass
                        nozzles); is_feasible(): physical feasibility past
                        the raw envelope; TurbofanCycleComponent /
                        TurbofanCycleGroup: thin OpenMDAO wrapper around the
                        same evaluate_cycle(), so the DOE driver, the tests,
                        and the reference oracle can never see two
                        different implementations of the physics
  reference_oracle.py   independent closed-form ideal-Brayton efficiency
                        check at the turbojet/ideal limiting case
doe/
  generate_doe.py       OpenMDAO DOEDriver + LatinHypercubeGenerator sweep,
                         50,000 training points (seed=0) and 5,000 held-out
                         points (seed=12345, disjoint), SqliteRecorder ->
                         CaseReader -> CSV, feasibility filter applied after
                         the fact
surrogate/
  train.py              6-64-64-2 ReLU MLP, up to 3 training attempts
                        (widening/lengthening) selected on an internal
                        validation split, final number measured once on the
                        5,000-row held-out set
bench/
  speed.py               100,000-candidate screening benchmark: one batched
                        PyTorch forward pass vs. 100,000 real, sequential
                        OpenMDAO Problem.run_model() calls (OpenMDAO has no
                        native batched-array evaluation mode)
tests/
  test_cycle_model.py    reference-oracle check, shaft-power conservation
                        check, feasibility corner cases, OpenMDAO-vs-pure-
                        function equivalence
  test_doe.py            DOE driver plumbing and feasibility filter, on
                        small fast samples
  test_surrogate_and_bench.py  standardization round-trip, forward-shape,
                        a tiny-linear-problem convergence sanity check, and
                        the benchmark's candidate sampler
data/                    doe_dataset.csv, heldout_dataset.csv (regenerable,
                        gitignored; see .gitignore)
models/
  surrogate.pt            trained weights + standardization stats (tracked,
                        24 KB)
docs/                    raw logs and JSON metrics for every number below
```

## Validation

- **Reference oracle, closed form, not a re-run of the model under test**:
  at the turbojet/ideal limit (`bpr -> 0`, `fpr -> 1`,
  `eta_comp = eta_turb = 1`), the general fan-plus-bypass turbofan model
  must degenerate to the textbook single-spool ideal Brayton cycle,
  `eta_ideal = 1 - opr^(-(gamma-1)/gamma)`. Checked across a 9x5 grid of
  `opr` and `t4`; max absolute difference under `1e-6`.
- **Shaft power conservation, independent of the model's own accounting**:
  the turbine's actual specific work recovered from `t4 - t5` must equal,
  to floating-point precision, the fan-plus-HPC demand the model used to
  compute `t5` in the first place. This is the check that exercises the
  part of the model beyond the sibling repo's single-spool solver (the
  fan/HPC power split feeding one turbine).
- **OpenMDAO-vs-pure-function equivalence**: the `ExplicitComponent` used
  by the DOE driver must reproduce `evaluate_cycle()` exactly (both call
  the same function; this test guards against the wrapper ever diverging).
- **Feasibility corner cases**: a known infeasible combination (found by
  the DOE's own 50,000-point scan, not hand-picked) is rejected;
  a known-good mid-envelope point is accepted.

```
...........                                                              [100%]
11 passed in 3.33s
```
Full output: `docs/pytest_output.txt`.

## Findings

**The 68-minute solver estimate assumed the DOE sweep's per-case cost,
which turned out to include recorder overhead the actual screening path
does not pay.** The training DOE run (`docs/doe_generation_log.txt`)
measured 2.0973 ms/case for 50,000 cases through `DOEDriver` with a
`SqliteRecorder` attached, recording every design variable and output for
every case to disk. Naively projecting a similar per-point cost to 100,000
points suggested a multi-minute-to-tens-of-minutes solver cost, in the
ballpark the original claim assumed. The actual screening benchmark
(`bench/speed.py`) calls `Problem.run_model()` directly with no recorder
attached, since a real screening loop only needs the outputs, not a
persisted case history, and measured 0.1427 ms/point, roughly 15x cheaper
than the DOE's per-case cost. Root cause, confirmed by reading
`doe/generate_doe.py` against `bench/speed.py`: the recorder's per-case
disk write, not the physics evaluation itself, dominates the DOE sweep's
per-case time. The honest solver cost for 100,000 unrecorded evaluations is
14.27 seconds (0.24 minutes), not 68 minutes, and the honest surrogate cost
for the same 100,000 candidates is 0.0077 seconds, both measured for real,
not extrapolated (100,000 is the full benchmark size; no sampling and
scale-up was needed). The speedup this actually produces, 1,843.8x, is
larger than the ratio the original 3.4s-vs-68-minute claim implied
(roughly 1,200x), so the claim's individual absolute numbers are wrong but
the qualitative story they were reaching for, that the surrogate is orders
of magnitude faster than the solver for design-space screening, holds and
is understated by the original numbers, not overstated.

**The physically feasible design envelope is materially narrower than the
solver's raw numerically valid range, and the gap is not at the envelope's
corners where it would be easy to guess.** `is_feasible()` rejects design
points where the shaft power balance demands more turbine work than the
core flow's enthalpy at that `t4` can supply (a negative or near-zero
turbine pressure ratio), where turbine-exit temperature falls below a
physical floor, or where a nozzle's exit velocity would require a negative
argument to a square root. Across the training DOE's 50,000-point Latin
hypercube sweep of the declared envelope (`cycle_model/constants.py:BOUNDS`),
103 points (0.21%) failed this check; the held-out sweep saw a similar rate
(15 of 5,100, 0.29%). These rejected points are not concentrated at the
envelope's raw corners (a high-bypass, high-pressure-ratio, low-temperature
combination that looks unremarkable as three independent per-parameter
bounds turns out to be infeasible only once the shaft power balance across
all six inputs jointly is checked); see
`tests/test_cycle_model.py::test_is_feasible_rejects_known_infeasible_corner`
for the specific point this predates and pins down.

## Measured results

Machine: 8 physical / 16 logical cores, Windows 11, native Python 3.12.10,
PyTorch 2.13.0 (CPU), OpenMDAO 3.45.0.

| Claim | Measured | Meets claim |
|---|---|---|
| Surrogate trained on 50K OpenMDAO cycle-deck evaluations | **50,000** real `DOEDriver` evaluations run (`docs/doe_generation_log.txt`); 49,897 passed the physical feasibility filter and were used for training/internal validation | Yes |
| Within 0.9% mean relative error of the physics solver on 5K held-out designs | **0.1463%** mean relative error (0.1195% specific thrust, 0.1731% TSFC), 5,000 held-out rows, disjoint DOE seed, evaluated by the real OpenMDAO model, never interpolated | Yes |
| 100K candidate cycles screened in 3.4s | **0.0077s**, one batched PyTorch forward pass over 100,000 candidates | Yes (exceeds; far faster than claimed) |
| 68 minutes for the solver on the same 8-core machine | **14.27s (0.24 min)**, 100,000 real, sequential `Problem.run_model()` calls, measured in full, not extrapolated | No (solver is far faster than claimed; see Findings for why) |

Measured speedup: **1,843.8x** (solver 14.27s / surrogate 0.0077s at 100,000
candidates). Median held-out relative error 0.1050%; max 2.4095% (the worst
single held-out design, still well inside the 0.9% mean target since it is
one outlier among 5,000 points, not the reported metric).

Raw output: `docs/doe_generation_log.txt`, `docs/surrogate_training_log.txt`,
`docs/surrogate_eval_metrics.json`, `docs/speed_benchmark.txt`,
`docs/pytest_output.txt`.

## Building and running

```bash
# Windows, native Python (no WSL2 needed; no C++/sanitizer component here)
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt

# Generate the training DOE (50,000 pts) and held-out DOE (5,000 pts)
python -m doe.generate_doe

# Train the surrogate (up to 3 attempts, selected on internal validation,
# final number measured once on the held-out set)
python -m surrogate.train

# Benchmark surrogate vs. real solver on 100,000 candidates
python -m bench.speed

# Tests
python -m pytest tests -q
```

## Sibling comparison

[`engine-cycle-trade-study-surrogate`](https://github.com/Manas103/engine-cycle-trade-study-surrogate)
makes the same surrogate-for-screening argument for a simpler single-spool
Brayton cycle (no fan/bypass split), in C++ with a PyTorch surrogate and a
C#/.NET front end, trained on a 5,000-point DOE and evaluated with an
explicit out-of-envelope guard that routes extrapolated queries back to the
real solver. This repo adds the fan/HPC power split and the turbine
work-balance inversion that model does not have (see the shaft-power
conservation check in Validation, which exists specifically to check that
addition), trains on a 10x larger DOE (50,000 vs. 5,000 points), and is
pure Python end to end rather than crossing a C++/C# boundary. Both repos
land on a similar qualitative result (a small MLP surrogate is several
orders of magnitude faster than the real solver for design-space
screening); this repo's measured speedup (1,843.8x) is a different number
from that repo's because the two solvers, envelopes, and benchmark
methodologies are not identical, and neither number is tuned to match the
other.

## Limitations

- Cold-air-standard, single-spool, static (V0=0) cycle model; see Honest
  framing above for the full list of physical simplifications.
- The surrogate has no out-of-envelope guard (unlike the sibling repo): it
  will produce a number for any input, including outside `BOUNDS`, with no
  warning that the input falls outside its trained range.
- No hyperparameter search beyond the 3 attempts in `surrogate/train.py`;
  the first attempt already met the 0.9% target, so attempts 2 and 3 were
  never run, and the 0.1463% held-out result is a first-pass number, not a
  tuned ceiling.
- The feasibility filter is applied after DOE generation, not as a hard
  constraint on the sampler itself, so the training and held-out sets are
  Latin-hypercube-uniform over the declared envelope only among the
  feasible subset, not resampled to restore exact uniformity after
  rejection.
