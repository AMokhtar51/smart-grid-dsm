# Smart Grid DSM contract

This is the normative specification. `src/optimization/evaluator.py` is frozen:
its interface, formulas and golden values must not change. Everything else may
be extended as long as the defaults reproduce the behaviour below.

## Scope

Schedule four home appliances over one day of 24 hourly slots. A schedule is a
flat list of start slots, one gene per job. Two optimisers are implemented: a
genetic algorithm (GA) and a memetic algorithm (MA, GA plus local search).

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

`W_PEAK = 10.0` weights 1 kW of peak net import at 10 cost units so peak shaving
drives scheduling alongside ToU cost savings.

## Evaluator interface (frozen)

`from src.optimization import evaluator`

- `evaluate(chromosome, prices=None, use_solar=None, use_base_load=None)`
  returns `feasible`, `violations`, `cost`, `peak`, `penalty`, `objective`,
  `net_import`, `load_profile`.
- `baseline_chromosome()` returns `[18, 20, 16, 17, 18, 19, 18, 19, 20]`.
- `load_profile()`, `net_profile()`, `before_after_profiles()`, `savings()`,
  `appliance_runs()`.
- `appliance_runs()` is display-only: chunks are merged into
  `[start, end_exclusive)` runs, with `interruptions = runs - 1`.
- `reset_eval_count()` and `eval_count()` expose the global evaluation counter.

The evaluator never sorts or rewrites the chromosome. Baseline goldens: cost
69.964 (ToU), peak 9.869 kW, zero violations. The feasible schedule
`[8, 14, 10, 11, 12, 13, 5, 6, 7]` (WM 08-09, DW 14-15, EV 10-13, WH 05-07)
has cost 28.2, peak 4.7 and objective 75.2. No cost optimum is proven.

## Algorithm interface

`from src.optimization import ga, memetic`

- `ga.run_ga(seed, budget=None, record_history=False, **params)`.
- `memetic.run_memetic(seed, budget=None, record_history=False, **params)`.
- Both reset the evaluation counter, build the same initial population for a
  seed, share the evaluation budget, and return `best_chromosome`,
  `best_result`, `evaluations_used`, `initial_best_objective`, `execution_time`.
- `record_history=True` adds per-generation `history` (best, mean, worst,
  best/mean cost and peak, best-so-far cost/peak, evaluations) and per-evaluation
  `trace`. MA history entries also contain `local_search_evaluations` and
  `local_search_time`.
- MA adds `ls_calls`, `ls_evaluations`, `ls_skips`, `ls_time`. Each generation it
  scans the sorted population and polishes the first `LOCAL_SEARCH_TOP_K`
  individuals not previously polished, capped at `LOCAL_SEARCH_MAX_EVALS` per
  call and `LOCAL_SEARCH_BUDGET_FRACTION` of the total budget. Whole-appliance
  group shifts preserve gaps between chunks. Local-search evaluations count
  against the same budget.
- Defaults: population 50, tournament 3, elitism 2, crossover 0.8, mutation
  0.1, one-point crossover, random-reset mutation, generational survival,
  top-k 2, maximum shift 3, max evals/call 70, LS budget fraction 0.4, group
  shift enabled.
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

## Experiments and analysis

One command (discussion, convergence, figures, analysis):

```sh
python3 -m src.experiments all
```

Equivalent per stage:

```sh
python3 -m src.experiments discussion   # discussion_<factor>.png
python3 -m src.experiments convergence  # convergence_*.png, profiles_tou.png, savings_summary.png
```

Each subcommand accepts `--seeds` (`0-29`, lists, or comma-separated values).
Discussion also accepts `--budgets`; convergence accepts `--convergence-budget`.
No raw CSV files are stored. The figures and `results/analysis.md` (written by
`all`) are produced from the same in-memory rows:

- `convergence_ga.png`, `convergence_ma.png`, `convergence_compare.png`
- `discussion_parent_selection.png`, `discussion_crossover.png`,
  `discussion_mutation.png`, `discussion_mutation_rate.png`,
  `discussion_population_size.png`, `discussion_elitism.png`,
  `discussion_survivor_selection.png`, `discussion_local_search.png`
- `profiles_tou.png`, `savings_summary.png`
- `analysis.md` - convergence, savings, runtime, and one-factor tables

Factor comparisons report means, standard deviations, best/worst objectives,
mean execution times, and plots (`results/discussion_<factor>.png` and
`results/analysis.md`).

## Tests

`python3 -m pytest` runs 65 tests in three files: `tests/test_model.py`,
`tests/test_algorithms.py`, and `tests/test_app_logic.py`. They pin the
instance, baseline and 4.7 kW goldens, violation handling, every operator and
parent/survivor selection method, deterministic GA/MA runs, equal conditions,
execution timing, local-search counters, budget edges and group shifts,
override restoration and penalty dominance, the full experiment pipeline
(including `analysis.md`), experiment figure outputs, GUI compute logic and
rendering, and figure generation from in-memory rows.

The GUI is `streamlit run src/gui/app.py`. It exposes algorithm,
budget, seed, peak weight, GA/MA parameters and an editable appliance table
through `overrides()`.
