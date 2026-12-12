# Smart Grid DSM contract

This is the normative specification. `src/optimization/evaluator.py` is frozen:
its interface, formulas and golden values must not change. Everything else may
be extended as long as the defaults reproduce the behaviour below.

## Scope

Schedule four home appliances over one day of 24 hourly slots. A schedule is a
flat list of start slots, one gene per job. Two optimisers are implemented: a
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

`latest_end` is exclusive; the window is `[earliest_start, latest_end)`.
Interruptible appliances become one job per slot and their chunks must not
overlap. `N_GENES = 9`; the product of the inclusive start ranges is
`SEARCH_SPACE_SIZE = 102190400000`.

Sources: washing-machine and dishwasher power/duration come from REFIT House 2
(Zenodo 5063428, CC BY 4.0; 350 and 487 detected cycles). EV and water-heater
parameters are hand-set; interruptibility is hand-set for all four appliances.
Solar and base load are illustrative hand-set profiles. Prices are relative
units per kWh from `config/pricing.json`.

## Time, load and objective

- Slot `h` covers `[h, h+1)`, with no midnight wrap.
- Net import: `max(0, appliance_load + base_load - solar)`.
- Cost: `sum(net_import[h] * price[h])`; peak: `max(net_import)`.
- Objective (lower is better): `cost + W_PEAK * peak + W_PENALTY * violations`.
- Weights: `W_COST = 1.0`, `W_PEAK = 10.0`, `W_PENALTY = 1000.0`.
- Household cap: 10.0 kW net import; each cap breach is one violation.
- A start outside a job window is a violation. Two chunks of the same appliance
  in one slot are a violation; overlapping appliance power is counted once. A
  non-integer gene is a violation and contributes no load.

`W_PEAK = 10.0` was selected by a 30-seed sweep at budget 1000 over
`{1, 2, 5, 10}`. No candidate reached the 4.7 kW bound on more than half of all
runs, so the fallback chose the weight with the most bound-reaching runs. The
rule uses peak achievement, not which algorithm won. See
`results/analysis.md` (and `results/tradeoff_cost_peak.png`).

## Evaluator interface (frozen)

`from src.optimization import evaluator`

- `evaluate(chromosome, prices=None, use_solar=None, use_base_load=None)`
  returns `feasible`, `violations`, `cost`, `peak`, `penalty`, `objective`,
  `components`, `net_import`, `load_profile`.
- `baseline_chromosome()` returns `[18, 20, 16, 17, 18, 19, 18, 19, 20]`.
- `load_profile()`, `net_profile()`, `baseline_net_profile()`,
  `before_after_profiles()`, `savings()`, `appliance_runs()`.
- `appliance_runs()` is display-only: chunks are merged into
  `[start, end_exclusive)` runs, with `interruptions = runs - 1`.
- `reset_eval_count()` and `eval_count()` expose the global evaluation counter.

The evaluator never sorts or rewrites the chromosome. Baseline goldens: cost
69.964 (ToU), peak 9.869 kW, zero violations. The feasible schedule
`[8, 14, 10, 11, 12, 13, 5, 6, 7]` (WM 08-09, DW 14-15, EV 10-13, WH 05-07)
has cost 28.2, peak 4.7 and objective 75.2.

EV-only enumeration gives a 4.7 kW lower bound (all other appliances ignored).
That schedule reaches 4.7 kW, so 4.7 kW is the minimum possible household peak
for this instance. No cost optimum is proven.

## Algorithm interface

`from src.optimization import ga, memetic`

- `ga.run_ga(seed, budget=None, record_history=False, **params)`.
- `memetic.run_memetic(seed, budget=None, record_history=False, **params)`.
- Both reset the evaluation counter, build the same initial population for a
  seed, share the evaluation budget, and return `best_chromosome`,
  `best_result`, `evaluations_used`, `initial_best_objective`.
- `record_history=True` adds per-generation `history` (best, mean, worst,
  best/mean cost and peak, best-so-far cost/peak, evaluations) and per-evaluation
  `trace`. MA history entries also contain `local_search_evaluations` and
  `local_search_time`.
- MA adds `ls_calls`, `ls_evaluations`, `ls_skips`, `ls_time`. Each generation it
  scans the sorted population and polishes the first `LOCAL_SEARCH_TOP_K`
  individuals not previously polished. Whole-appliance group shifts preserve
  gaps between chunks. Local-search evaluations count against the same budget.
- Defaults: population 50, tournament 3, elitism 2, crossover 0.8, mutation
  0.1, one-point crossover, random-reset mutation, generational survival,
  top-k 2, maximum shift 3, group shift enabled.
- Operator choices: `tournament|roulette|rank`;
  `one_point|two_point|uniform`; `random_reset|shift|swap`;
  `generational|mu_plus_lambda|steady_state`. `steady_state` lets each
  offspring replace the worst non-elite only if it improves it.
- `src.optimization.overrides.overrides(w_peak=None, windows=None,
  appliance_params=None)` temporarily changes the in-memory
  instance. `windows` maps an appliance to `(earliest_start, latest_end)`;
  `appliance_params` accepts `power_kw`, `duration_slots`, `interruptible`,
  `earliest_start`, `latest_end`. All fields are restored in `finally`,
  including when validation fails.

## Experiments and statistics

One command (benchmark, discussion, sweep, convergence, figures, analysis):

```sh
python -m src.experiments all
```

Equivalent per stage:

```sh
python -m src.experiments benchmark    # savings_summary.png
python -m src.experiments discussion   # discussion_<factor>.png
python -m src.experiments sweep        # tradeoff_cost_peak.png
python -m src.experiments convergence  # convergence_*.png, profiles_tou.png
```

Each subcommand accepts `--seeds` (`0-29`, lists, or comma-separated values).
Benchmark and discussion also accept `--budgets`; sweep and convergence accept
a single `--budget`. No raw CSV files are stored. The figures and the optional
`results/analysis.md` summary (written by `all`) are produced from the same
in-memory rows:

- `convergence_ga.png`, `convergence_ma.png`, `convergence_compare.png`
- `discussion_parent_selection.png`, `discussion_crossover.png`,
  `discussion_mutation.png`, `discussion_mutation_rate.png`,
  `discussion_population_size.png`, `discussion_elitism.png`,
  `discussion_survivor_selection.png`, `discussion_local_search.png`
- `profiles_tou.png`, `tradeoff_cost_peak.png`, `savings_summary.png`
- `analysis.md` - tables for the benchmark, savings, sweep and discussion study

Comparisons use a two-sided exact Wilcoxon signed-rank test on paired seeds,
then Holm correction: across budgets for benchmark, and within each budget row of
a factor table for discussion. All-zero differences
give p = 1 and the label `identical`; no uncorrected p-value is reported as
significant. Medians, means, standard deviations, best, worst and median paired
differences are written alongside the corrected p-values in `analysis.md`.

## Final evidence

Best found at `W_PEAK = 10`, budget 5000, 30 seeds (not a certified cost
optimum; all benchmark runs were feasible). "Best" is the minimum-objective
run; lower-cost schedules with a higher peak also exist.

| baseline cost | cost of best schedule | peak of best schedule | best objective | cost saving | peak saving |
|---|---|---|---|---|---|
| 69.964 | 24.869 | 4.7 | 71.869 | 64.45% | 52.38% |

At budget 5000 the GA/MA medians and number of runs at the 4.7 kW bound were:
72.316/71.869 (22/30 and 24/30).

MA is significantly better at budget 100, but not consistently
better at budgets 1000-5000. Its local search consumes about 85% of the
evaluation budget at budgets 500-5000. The one-factor discussion found no
parent-selection, crossover or survivor-selection setting that survived Holm
correction in every budget; isolated significant results are small-study
effects, not a general tuning claim. Tables: `results/analysis.md`; plots:
`results/discussion_<factor>.png`.

Interruptions are common: at `W_PEAK = 10`, 58/60 sweep runs contain at least
one interruption, EV is split in 41/60, and the water heater in 53/60. At the
4.7 kW bound, 25/26 runs split the water heater but only 12/26 split the EV; one
bound-reaching schedule has no interruptions.

## Tests

`python -m pytest` runs 47 tests in three files: `tests/test_model.py`,
`tests/test_algorithms.py`, and `tests/test_app_logic.py`. They pin the
instance, baseline and 4.7 kW goldens, violation handling, operators,
deterministic GA/MA runs, local-search counters and group shifts, override
restoration, exact signed-rank and Holm helpers, experiment figure outputs, GUI
compute logic, and figure generation from in-memory rows.

The GUI is `streamlit run src/gui/app.py`. It exposes algorithm,
budget, seed, peak weight, GA/MA parameters and an editable appliance table
through `overrides()`.
