# Smart Grid Energy Load Balancing (DSM)

Smart-grid Demand Side Management: schedule shiftable home appliances over a 24-hour period to minimise electricity cost under dynamic time-of-use pricing and reduce peak grid load, while respecting appliance operating windows.

## Overview

This repository implements Phase 1 (Constraint Modelling): appliance profiles (power draw, duration, interruptible vs. uninterruptible cycles) and dynamic electricity pricing tiers, in `src/constraints/`.

On top of the constraints package it provides the optimisation algorithms: a Genetic Algorithm (GA) and a Memetic Algorithm (MA, which adds a local search to the GA), both in `src/optimization/`. An experiment runner in `src/simulations/` compares GA and MA across seeds and evaluation budgets, and the simulation module produces the before/after load-profile plot and the comparative report in `results/`.


## Features

- Appliance profiles with power (kW), duration (hourly slots), interruptibility, and allowed time windows
- Dynamic pricing tiers covering all 24 hours, with gap/overlap/coverage validation
- Shared 24-slot day grid and slot validation
- Loaders for appliances and pricing, with round-trip serialisation
- REFIT House 2 appliance profiles shipped in `data/processed/appliances.json` (the EV charger and water heater are marked as assumed)
- Frozen evaluator contract and optimisation configuration for downstream teams
- Configurable GA operators (parent selection, crossover, mutation, survivor selection) and flat/ToU/spiky price scenarios
- Per-generation convergence history, one-factor-at-a-time discussion experiments, and an illustrative peak-shaving demo

## Project structure

```
config/pricing.json              Time-of-use pricing tiers
data/processed/appliances.json   Appliance profiles consumed by all teams
docs/CONTRACT.md                 Frozen v2 contract and schema
docs/HANDOFF.md                  Handoff notes for GA/MA and results teams
results/                         Generated summaries, plots, reports and experiment outputs
src/constraints/                 Appliance model, pricing tiers, time grid, loaders
src/optimization/                Config, evaluator, GA and MA (memetic) algorithms
src/simulations/                 Experiment runner, discussion experiments and peak demo
tests/test_constraints.py        Constraint schema, tier, loader tests
tests/test_contract.py           Frozen evaluator contract tests
tests/test_optimization.py       Operators, GA and MA tests
tests/test_extensions.py         History, operator-choice, scenario and peak-note tests
```

## Requirements

- Python 3.10+ (uses `int | None` type hints)
- Standard library only for the constraints package
- Optional: `numpy`, `pandas` (listed in `requirements.txt`; used by the notebook/downstream)
- `matplotlib` (plots) and `pytest` (tests); these are listed in `requirements.txt`


## Installation

```sh
git clone <repo-url>
cd smart-grid-dsm
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

- `config/pricing.json` — ToU tiers: `off_peak` 0.5 (0-6), `standard` 1.0 (6-17), `peak` 2.0 (17-22), `standard` 1.0 (22-24). Prices are relative units per kWh. The evaluator also accepts `flat` and `spiky` scenarios without changing this file.
- `data/processed/appliances.json` — appliance profiles (`power_kw`, `duration_slots`, `interruptible`, `earliest_start`, `latest_end`, `assumed`, `n_cycles`).
- `src/optimization/solver_config.py` — objective weights (`W_COST=1.0`, `W_PEAK=1.0`, `W_PENALTY=1000.0`), GA/MA parameters, and additive operator choices:
  - `PARENT_SELECTION`: `tournament` (default) | `roulette` | `rank`
  - `CROSSOVER_METHOD`: `one_point` (default) | `two_point` | `uniform`
  - `MUTATION_METHOD`: `random_reset` (default) | `shift` | `swap`
  - `SURVIVOR_SELECTION`: `generational` (default) | `mu_plus_lambda`
  - `OPTIMIZE_SCENARIO`: `tou` (default) | `flat` | `spiky`
  - `LOCAL_SEARCH_TOP_K`: number of best individuals the memetic algorithm polishes per generation
- No environment variables are used.

## How to run

Run the full test suite:

```sh
python -m pytest
```

Run constraint tests:

```sh
python tests/test_constraints.py
```

Run frozen contract tests:

```sh
python tests/test_contract.py
```

Expected output for both standalone test commands: `ALL PASS`.

Experiment runner (GA vs MA across flat/ToU/spiky scenarios, 30 seeds and several budgets):

```sh
python -m src.simulations.run_experiments
```

It writes to `results/`:

- `summary.md`, `summary.csv`, `runs.csv` — GA vs MA comparison tables and per-run data.
- `profiles_<scenario>.png`, `report_<scenario>.md` — before/after net-import plot and per-slot report for each scenario.
- `convergence_ga_<scenario>.png`, `convergence_ma_<scenario>.png`, `convergence_compare_<scenario>.png` — best/mean/worst per generation and GA-vs-MA comparison.
- `discussion_*` — one-factor-at-a-time experiments (parent selection, crossover, mutation, population size, survivor selection, elitism, local search).
- `peak_demo_relaxed_ev.*` — a clearly labelled **illustrative** peak-shaving demo on a relaxed EV window; this is not a result for the frozen instance.

You can also run the discussion experiments on their own:

```sh
python -m src.simulations.run_discussion_experiments
```

### Peak note

On the frozen instance the net peak is invariant at 7.5 kW: the 7 kW EV charger must occupy four slots in 0..8 where solar generation is zero or weak, so at least one EV slot imports 7.0 + 0.5 = 7.5 kW. The optimiser reduces cost, but it cannot reduce the peak below the baseline. The relaxed-EV demo exists only to illustrate what peak shaving would look like on a non-frozen profile.


## Usage example

```python
from src.constraints import load_appliances, load_pricing, SLOTS_PER_DAY

appliances = load_appliances()      # list[Appliance]
pricing = load_pricing()            # PricingTiers
print(pricing.price_at(18))         # 2.0
print(pricing.price_vector())       # 24 prices
print([a.name for a in appliances])
```

## Testing

```sh
python -m pytest
```

Individual test files can also be run directly:

```sh
python tests/test_constraints.py
python tests/test_contract.py
python -m pytest tests/test_optimization.py tests/test_extensions.py
```

## Troubleshooting

- `ModuleNotFoundError: No module named 'src'`: run commands from the repository root, or set `PYTHONPATH` to the repo root.
- `FileNotFoundError ... appliances.json`: check that `data/processed/appliances.json` is present; it is shipped with the repository.
- Syntax errors on Python < 3.10: upgrade to Python 3.10+.


## Contributors and License

- Contributors: TODO: confirm
- License: TODO: confirm (no license file present in the repository)
