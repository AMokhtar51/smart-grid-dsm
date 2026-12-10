# Handoff: Team 2 (GA/MA) & Team 3 (Simulation & Results)

Read this plus docs/CONTRACT.md (frozen interface). Run everything from the
repo root. Split 1 gives you working data, config, and a tested evaluator —
you never touch the constraint internals.

## The problem in one paragraph

10 jobs must each start somewhere inside their allowed window in a 24-slot
(hourly) day. A **chromosome = list of 10 start slots**. Electricity cost and
peak grid import depend on when jobs run (prices vary by hour, solar offsets
load midday). The evaluator already handles windows, chunk overlaps, the
household cap, and penalties — the GA only evolves start slots.

## Try it in 60 seconds (no implementation needed)

```python
from src.optimization import config, evaluator

chrom = evaluator.baseline_chromosome()   # valid schedule: list of 10 ints
res = evaluator.evaluate(chrom, scenario="tou")
print(res["feasible"], res["cost"], res["peak"])
print(res["net_import"])                  # 24 grid-import kW values
```

## Team 2: GA (`src/optimization/ga.py`)

`run_ga(seed, budget=None, record_history=False)` is implemented and returns:

```python
{
    "best_chromosome": list[int],
    "best_result": {...},   # full evaluator result
    "evaluations_used": int,
    # "history": [...]     # only when record_history=True
}
```

- Gene i bounds: `config.JOBS[i]["earliest_start"]` .. `["latest_start"]` inclusive.
- Fitness: `evaluator.evaluate(chrom, scenario=config.OPTIMIZE_SCENARIO)["objective"]` — lower is better.
- Budget: `config.EVALUATION_BUDGET` evaluations; `evaluator.reset_eval_count()` / `eval_count()` track them.
- `record_history=True` adds one row per generation with `generation`, `best`,
  `mean`, `worst`, and `evaluations`. The default return shape is unchanged.
- Compare GA vs MA over `config.SEEDS` (30) with the same budget.

Result dict from `evaluate`: `feasible, violations, cost, peak, penalty,
objective, net_import (24 slots), load_profile (24 slots)`.

## Team 3: Memetic Algorithm and results

### `src/optimization/memetic.py`

`run_memetic(seed, budget=None, record_history=False)` is a GA plus a
gene-shift hill climb on the top `config.LOCAL_SEARCH_TOP_K` individuals per
generation. History rows also record `local_search_evaluations` and
`local_search_time` (seconds spent in local search that generation).

### Configurable operators

`src/optimization/solver_config.py` exposes additive choices; every default
reproduces the original behaviour:

| Key | Default | Alternatives |
|---|---|---|
| `PARENT_SELECTION` | `tournament` | `roulette`, `rank` |
| `CROSSOVER_METHOD` | `one_point` | `two_point`, `uniform` |
| `MUTATION_METHOD` | `random_reset` | `shift`, `swap` |
| `SURVIVOR_SELECTION` | `generational` | `mu_plus_lambda` |
| `OPTIMIZE_SCENARIO` | `tou` | `flat`, `spiky` |
| `LOCAL_SEARCH_TOP_K` | `2` | any positive integer |

### `src/simulations/simulate.py`

- `plot_profiles(chromosome, scenario=None, out=None)` — baseline vs optimised
  net import, annotates both peaks and the cost/peak change.
- `save_report(chromosome, scenario=None, out=None)` — per-scenario markdown
  with cost/peak table, appliance sources, per-slot table, and the frozen-peak
  note.
- `plot_history(...)` / `plot_history_comparison(...)` — per-generation
  convergence figures.
- Numeric wrappers `before_after_profiles` and `savings_summary` are thin
  aliases over the frozen evaluator.

### `src/simulations/run_experiments.py`

Runs GA and MA for `flat`, `tou` and `spiky` at
`config.EVALUATION_BUDGET`-sized budgets over 30 seeds and writes to
`results/`:

- `summary.md`, `summary.csv`, `runs.csv`
- `profiles_<scenario>.png`, `report_<scenario>.md`
- `convergence_{ga,ma}_<scenario>.png`, `convergence_compare_<scenario>.png`

It also invokes the one-factor-at-a-time discussion experiments
(`run_discussion_experiments.py`) and the illustrative peak demo
(`peak_demo.py`).

## The two report numbers

- **Cost savings**: `evaluator.savings(chrom)["cost_savings_pct"]`
- **Peak shaving**: `evaluator.savings(chrom)["peak_savings_pct"]`
- Profiles to plot: `evaluator.before_after_profiles(chrom)["baseline"]` vs
  `["optimized"]` — two 24-value lists, one chart.

## Frozen peak note (important for the report)

On the frozen instance the net peak is **invariant at 7.5 kW**. The EV charger
draws 7.0 kW and must occupy four slots in 0..8, where solar generation is zero
or weak; at least one EV slot therefore imports 7.0 + 0.5 = 7.5 kW. The
optimiser reduces cost, but no schedule can reduce the frozen peak below the
baseline. Report the 7.5 kW floor and explain it; do **not** claim a peak
reduction on the frozen instance.

`results/peak_demo_relaxed_ev.md` is a clearly labelled, experiment-only
illustration on a widened EV window. It is created in memory and never touches
`src/optimization/evaluator.py`, `docs/CONTRACT.md`,
`data/processed/appliances.json` or `config/pricing.json`. It must not be
presented as a frozen-instance result.

## Definition of done

- `python -m pytest` passes (constraints, contract, optimization, extensions).
- `python -m src.simulations.run_experiments` completes within budget and
  writes the summaries, per-scenario plots/reports, convergence figures,
  discussion outputs and the labelled peak demo to `results/`.
- `python tests/test_contract.py` still passes (goldens may be updated only if
  config/data changed — never by editing the test to match broken code).
