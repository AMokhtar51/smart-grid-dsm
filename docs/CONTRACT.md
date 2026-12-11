# Smart Grid DSM contract

## Scope

Schedule four home appliances over one day of 24 hourly slots. A schedule is a
flat list of start slots, one gene per job. Two algorithms are implemented: a
genetic algorithm (GA) and a memetic algorithm (MA, GA plus local search).
Exhaustive enumeration is used only to validate a peak lower bound; it is not a
third optimiser.

## Instance

| appliance | power_kw | duration_slots | interruptible | window | baseline start |
|---|---|---|---|---|---|
| washing_machine | 0.369 | 2 | no | 08-22 | 18 |
| dishwasher | 0.747 | 2 | no | 12-23 | 20 |
| ev_charger | 7.0 | 4 | yes (1-slot chunks) | 00-20 | 16 |
| water_heater | 2.0 | 3 | yes (1-slot chunks) | 05-22 | 18 |

`latest_end` is exclusive. The window column shows `[earliest_start,
latest_end)`. Interruptible appliances become one job per slot; their chunks
must not overlap. The resulting job count is `N_GENES = 9`; the product of the
inclusive start ranges is `SEARCH_SPACE_SIZE = 102190400000`.

Sources and assumptions: washing-machine and dishwasher power/duration come
from REFIT House 2 (Zenodo 5063428, CC BY 4.0; 350 and 487 detected cycles).
The EV charger and water heater are not monitored in House 2, so all their
parameters are hand-set. The interruptibility flags are hand-set for all four
appliances. Solar generation and base load are hand-set illustrative profiles,
not measurements. Prices are relative units per kWh from `config/pricing.json`;
`spiky` multiplies four deterministic slots from the ToU profile by three.

## Time, load, and objective

- Slot `h` covers `[h, h+1)`, with no midnight wrap.
- Net import per slot: `max(0, appliance_load + base_load - solar)`.
- Cost: `sum(net_import[h] * price[h])`.
- Peak: `max(net_import)`.
- Objective: `cost + W_PEAK * peak + W_PENALTY * violations`, lower is better.
- Weights: `W_COST = 1.0`, `W_PEAK = 10.0`, `W_PENALTY = 1000.0`.
- Household cap: 10.0 kW net import; each cap breach is one violation.
- A start outside a job window is a violation. Two chunks of the same appliance
  in one slot are a violation; the overlapping appliance power is counted once
  rather than twice. A non-integer gene is a violation and contributes no load.

`W_PEAK = 10.0` was selected from a 30-seed sweep at budget 1000 over
`W_PEAK in {1, 2, 5, 10}`. No candidate reached the 4.7 kW bound on more than
half of all runs, so the fallback chose the weight with the most bound-reaching
runs. The choice uses peak achievement, not which algorithm won.

| W_PEAK | Algorithm | Runs at 4.7 kW | Median cost | Median peak | Mean EV interruptions | Mean WH interruptions | Runs with an interruption |
|---|---|---|---|---|---|---|---|
| 1 | GA | 0/30 | 20.1000 | 7.5000 | 0.93 | 0.73 | 25/30 |
| 1 | MA | 0/30 | 21.0000 | 7.5000 | 1.93 | 0.90 | 30/30 |
| 2 | GA | 0/30 | 20.1000 | 7.5000 | 1.00 | 0.80 | 27/30 |
| 2 | MA | 1/30 | 20.9000 | 7.5000 | 1.77 | 1.03 | 30/30 |
| 5 | GA | 10/30 | 24.8690 | 5.6500 | 0.83 | 1.17 | 29/30 |
| 5 | MA | 6/30 | 23.2190 | 6.7500 | 1.27 | 1.23 | 30/30 |
| 10 | GA | 15/30 | 26.0240 | 4.8735 | 0.77 | 1.17 | 28/30 |
| 10 | MA | 11/30 | 25.7085 | 5.3000 | 1.00 | 1.37 | 30/30 |

Raw evidence: `results/sweep.csv`, `results/sweep_summary.md`.

## Evaluator interface

`from src.optimization import evaluator`

- `evaluate(chromosome, prices=None, scenario=None, use_solar=None, use_base_load=None)`
  returns `feasible`, `violations`, `cost`, `peak`, `penalty`, `objective`,
  `components`, `net_import`, `load_profile`.
- `baseline_chromosome()` returns `[18, 20, 16, 17, 18, 19, 18, 19, 20]`.
- `load_profile()`, `net_profile()`, `baseline_net_profile()`,
  `before_after_profiles()`, `savings()`, `appliance_runs()`.
- `appliance_runs()` is display-only: chunks are sorted and merged into
  `[start, end_exclusive)` runs, with `interruptions = runs - 1`.
- `reset_eval_count()` and `eval_count()` expose the global evaluation counter.

The evaluator never sorts or rewrites the chromosome. Baseline golden values:
cost 40.832 (flat), 69.964 (tou), 84.952 (spiky); peak 9.869 kW in all three
scenarios; zero violations. A feasible schedule with washing machine 08-09,
dishwasher 14-15, EV 10-13, and water heater 05-07 has cost 28.2, peak 4.7,
and objective 75.2 at tou.

The EV-only enumeration gives a lower bound of 4.7 kW because it ignores all
other appliances. The schedule above reaches 4.7 kW, so 4.7 kW is the minimum
possible household peak for this instance. No cost optimum is proven.

## Algorithm interface

`from src.optimization import ga, memetic`

- `ga.run_ga(seed, budget=None, record_history=False, **params)`.
- `memetic.run_memetic(seed, budget=None, record_history=False, **params)`.
- Both reset the evaluation counter, build the same initial population for a
  seed, share the evaluation budget, and return `best_chromosome`,
  `best_result`, `evaluations_used`, and `initial_best_objective`.
- `record_history=True` adds per-generation `history` and per-evaluation
  `trace`. MA history entries also contain `local_search_evaluations` and
  `local_search_time`.
- MA adds `ls_calls`, `ls_evaluations`, `ls_skips`. Each generation it scans
  the sorted population and polishes the first `LOCAL_SEARCH_TOP_K` individuals
  not previously polished. Whole-appliance group shifts preserve gaps between
  chunks. Local-search evaluations count against the same budget.
- Defaults: population 50, tournament 3, elitism 2, crossover 0.8, mutation
  0.1, one-point crossover, random-reset mutation, generational survival,
  top-k 2, maximum shift 3, group shift enabled.
- Operator choices: `tournament|roulette|rank`, `one_point|two_point|uniform`,
  `random_reset|shift|swap`, `generational|mu_plus_lambda`.

`src.optimization.overrides.overrides(w_peak=None, windows=None,
scenario=None, appliance_params=None)` temporarily changes the in-memory
instance. `windows` maps an appliance to `(earliest_start, latest_end)`;
`appliance_params` accepts `power_kw`, `duration_slots`, `interruptible`,
`earliest_start`, and `latest_end`. Job changes mutate `config.JOBS` in place;
duration or interruptibility changes rebuild the jobs. Appliance data, baseline
starts, job count, search-space size, weight, and scenario are restored in
`finally`, including when validation fails.

## Experiments and statistics

Commands:

```sh
python -m src.experiments benchmark
python -m src.experiments discussion
python -m src.experiments sweep
python -m src.experiments convergence
python -m src.plots
```

Each subcommand accepts `--seeds` (`0-29`, lists, or comma-separated values);
benchmark also accepts `--budgets`, discussion `--budgets`, and sweep and
convergence a single `--budget`. Raw per-seed data are written under `results/`:

- `runs.csv`, `benchmark_summary.md`
- `discussion_runs.csv`, `discussion_summary.md`
- `sweep.csv`, `sweep_summary.md`, `chosen_w_peak.txt`
- `convergence_generations.csv`, `convergence_evaluations.csv`,
  `best_schedules.csv`, `profile_<scenario>.csv`, `schedule_<scenario>.csv`
- `convergence_ga.png`, `convergence_ma.png`, `convergence_compare.png`,
  `profiles_<scenario>.png`, `tradeoff_cost_peak.png`

Plots read only these saved CSVs and never rerun optimisation. The comparisons
use a two-sided exact Wilcoxon signed-rank test on paired seeds, then Holm
correction. Benchmark correction is within each scenario across budgets;
discussion correction is within each budget row of a factor table. All-zero
differences give p = 1 and the label `"identical"`; no uncorrected p-value is
reported as significant. Medians, means, standard deviations, best, worst, and
median paired differences are written alongside the corrected p-values.

## Final evidence

Best found at `W_PEAK = 10`, budget 5000, 30 seeds (not a certified cost
optimum):

| scenario | baseline cost | best cost | best peak | best objective | cost saving | peak saving |
|---|---|---|---|---|---|---|
| flat | 40.832 | 24.669 | 4.7 | 71.669 | 39.58% | 52.38% |
| tou | 69.964 | 24.869 | 4.7 | 71.869 | 64.45% | 52.38% |
| spiky | 84.952 | 28.869 | 4.7 | 75.869 | 66.02% | 52.38% |

At budget 5000 the GA/MA medians and number of runs at the 4.7 kW bound were:
flat 71.716/71.716 (28/30 and 29/30); tou 72.316/71.869 (22/30 and 24/30);
spiky 76.116/75.869 (26/30 and 28/30). Every one of the 1080 benchmark runs was
feasible.

Paired MA-GA comparisons (median MA-GA difference, Holm-adjusted p):

| scenario | budget | MA better | Tie | MA worse | Median diff | Holm p | Label |
|---|---|---|---|---|---|---|---|
| flat | 100 | 26 | 0 | 4 | -8.2130 | 1.943e-05 | significant |
| flat | 250 | 21 | 0 | 9 | -2.6925 | 0.03096 | significant |
| flat | 500 | 16 | 0 | 14 | -1.6845 | 1 | not significant |
| flat | 1000 | 13 | 0 | 17 | 0.0845 | 1 | not significant |
| flat | 2000 | 14 | 5 | 11 | -0.0000 | 1 | not significant |
| flat | 5000 | 18 | 8 | 4 | -0.0470 | 0.005455 | significant |
| tou | 100 | 27 | 0 | 3 | -3.6615 | 9.587e-05 | significant |
| tou | 250 | 20 | 0 | 10 | -1.2315 | 0.2542 | not significant |
| tou | 500 | 12 | 0 | 18 | 1.2155 | 1 | not significant |
| tou | 1000 | 13 | 1 | 16 | 0.6000 | 1 | not significant |
| tou | 2000 | 12 | 4 | 14 | 0.0000 | 1 | not significant |
| tou | 5000 | 18 | 8 | 4 | -0.1310 | 0.1262 | not significant |
| spiky | 100 | 24 | 0 | 6 | -3.8470 | 0.006789 | significant |
| spiky | 250 | 18 | 0 | 12 | -2.4110 | 1 | not significant |
| spiky | 500 | 14 | 0 | 16 | 1.7315 | 1 | not significant |
| spiky | 1000 | 14 | 0 | 16 | 0.5350 | 1 | not significant |
| spiky | 2000 | 12 | 0 | 18 | 0.0610 | 1 | not significant |
| spiky | 5000 | 18 | 6 | 6 | -0.0470 | 0.06004 | not significant |

MA is clearly better at very small budgets and is not consistently better at
normal budgets. Its local search consumes most of the evaluation budget:
at budgets 500-5000 the mean local-search share is about 85-88%, so the
population has little room to evolve. The one-factor discussion found no
parent-selection, crossover, or survivor-selection setting that survived Holm
correction in every budget. The only corrected significant improvements were
mutation `swap` at budget 1000 (Holm p = 0.02402), population size 20 at budget
100 (Holm p = 0.02845; it was worse at budget 1000), and several MA-at-budget-100
comparisons. These are small-study effects, not a general tuning claim.

The MA instrumentation and group-shift change was also measured descriptively
on 30 seeds at budget 2000 (tou). Before: median objective 72.516, 158 total
local-search calls, median 726.5 local-search evaluations, 36.2% mean share of
the budget. After: median objective 73.871, 351 calls, median 1710 evaluations,
85.2% mean share, with skip events now recorded. The variants differ in more
than one mechanism, so no p-value is claimed; performance did not improve.
Raw data: `results/ma_before_after.csv` and `results/ma_before_after.md`.

Interruptions are common: at `W_PEAK = 10`, 58/60 sweep runs contain at least
one interruption, EV is split in 41/60, and the water heater is split in 53/60.
This does not support the earlier design-intent claim that a mid-range peak
weight splits the EV charge. At the 4.7 kW bound, 25/26 runs split the water
heater but only 12/26 split the EV; one bound-reaching schedule has no
interruptions. For example, tou MA seed 24 has EV 10-13 contiguous, water
heater 08-09 and 14-14, cost 24.869, peak 4.7, objective 71.869; tou GA seed 2
has EV 10-12 and 14-14, water heater 05, 09, 13, cost 25.454, peak 4.7.

## Tests

`python -m pytest` runs 42 tests in three files:
`tests/test_model.py`, `tests/test_algorithms.py`, and
`tests/test_app_logic.py`. They pin the instance, the baseline and 4.7 kW
goldens, violation handling, operators, deterministic GA/MA runs, local-search
counters and group shifts, override restoration, exact signed-rank and Holm
helpers, experiment output files, GUI compute logic, and plot regeneration from
saved CSVs.

The GUI is `streamlit run src/gui/app.py`. It exposes the scenario, algorithm,
budget, seed, peak weight, GA/MA parameters, and an editable appliance table
through `overrides()`. It shows cost and peak metrics, the schedule with run and
interruption labels, a stacked before/after profile, a convergence chart, and a
GA-vs-MA compare mode.
