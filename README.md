# Smart Grid Demand Side Management

Schedule four home appliances over 24 hourly slots under time-of-use (ToU)
prices, with solar generation, a base load and a 10 kW household cap.
Two optimisers are compared: a genetic algorithm (GA) and a memetic algorithm
(MA, GA plus local search).

The full write-up, literature review and references are in
[`report/REPORT.md`](report/REPORT.md). Its schematic figures are checked in and
can be regenerated with `python report/make_figures.py`.

## Instance

| appliance | power_kw | duration_slots | interruptible | window | baseline |
|---|---|---|---|---|---|
| washing_machine | 0.369 | 2 | no | 08-22 | 18 |
| dishwasher | 0.747 | 2 | no | 12-23 | 20 |
| ev_charger | 7.0 | 4 | yes (1-slot chunks) | 00-20 | 16 |
| water_heater | 2.0 | 3 | yes (1-slot chunks) | 05-22 | 18 |

`latest_end` is exclusive. A chromosome is 9 start slots (one per job):
`N_GENES = 9`, `SEARCH_SPACE_SIZE = 102,190,400,000`.

## Objective

Net import per slot is `max(0, appliance load + base load - solar)`. The
objective (lower is better) is

```text
cost + 10.0 * peak + 1000.0 * violations
```

where `cost = sum(net_import * price)` and `peak = max(net_import)`. Window
breaches and same-appliance chunk overlaps are violations; a household-cap
breach (`net_import > 10 kW`) is also a violation. `W_PEAK = 10.0` weights 1 kW
of peak import equal to 10 cost units.

## Setup

```sh
python3 -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
```

## Tests

```sh
python3 -m pytest
```

45 tests cover constraints, evaluator goldens, operators, deterministic GA/MA
runs, equal-condition budgets, execution timing, local-search counters,
override restoration and penalty dominance, experiment outputs, GUI compute
logic and figure generation.

## Run the experiments

One command runs every experiment and writes every figure plus `analysis.md`
(30 seeds `0-29`, convergence budget 2000, discussion budgets `250,500,1000`):

```sh
python3 -m src.experiments all
```

Individual stages, with optional seeds/budgets:

```sh
python3 -m src.experiments discussion   # one-factor-at-a-time plots
python3 -m src.experiments convergence  # convergence, profile and savings plots
```

Every subcommand accepts `--seeds` (`0-29`, lists, or comma-separated values).
`discussion` also accepts `--budgets` and `convergence` accepts
`--convergence-budget`.

## GUI

```sh
streamlit run src/gui/app.py
```

The GUI exposes the algorithm, budget, seed, peak weight, GA/MA
parameters and an editable appliance table. It shows cost and peak metrics,
the schedule with run/interruption labels, stacked before/after profiles,
convergence charts and a GA-vs-MA compare mode.

## Outputs

Everything is written under `results/`, and no raw CSV files are stored:

- `analysis.md` - convergence, savings, runtime and one-factor tables.
- `convergence_ga.png`, `convergence_ma.png` - best-so-far objective per
  generation for each algorithm.
- `convergence_compare.png` - GA versus MA on the shared evaluation budget.
- `discussion_parent_selection.png`, `discussion_crossover.png`,
  `discussion_mutation.png`, `discussion_mutation_rate.png`,
  `discussion_population_size.png`, `discussion_elitism.png`,
  `discussion_survivor_selection.png`, `discussion_local_search.png` - one
  figure per factor.
- `profiles_tou.png` - before/after household load under ToU pricing.
- `savings_summary.png` - cost and peak before/after comparison.

The GUI recomputes any single run on demand. Batch figures and `analysis.md`
are built from the same in-memory rows in one run, so no intermediate CSV is
needed.

## Key results

Best found at `W_PEAK = 10`, convergence budget 2000, 30 seeds (`0-29`; all runs
feasible). "Best" is the minimum-objective run, which trades cost against peak;
lower-cost schedules with a higher peak also exist.

| baseline cost | cost of best schedule | peak of best schedule | cost saving | peak saving |
|---|---|---|---|---|
| 69.964 | 24.869 | 4.700 kW | 64.45% | 52.38% |

Across 30 seeds at budget 2000, GA and MA reach mean objectives of
79.0485 ± 10.0375 (mean time 0.0534 s) and 78.0013 ± 9.0831 (mean time 0.0472 s)
respectively; MA beats GA on 15 of 30 seeds, ties on 6 and loses on 9.
Local search is capped at 70 evaluations per call and 40% of the shared budget,
allowing MA to complete 24 generations (vs 41 for GA) and differentiate GA
operator settings across budgets 250-1000.

## Data and assumptions

Washing-machine and dishwasher power/duration come from REFIT House 2 (Zenodo
5063428, CC BY 4.0; 350 and 487 detected cycles). The EV charger and water
heater are not monitored in House 2, so their parameters are hand-set;
interruptibility is hand-set for all four appliances. Solar and base load are
illustrative hand-set profiles. Prices are relative units per kWh from
`config/pricing.json`.

`python3 -m src.data.collect --house 2` downloads the cleaned REFIT CSV and
rebuilds `data/appliances.json`, preserving the hand-set EV/water-heater fields
and interruptibility flags. Running the optimiser, GUI, tests and plots does
not need the download.

## Layout

```text
├── README.md
├── requirements.txt
├── pytest.ini
├── config/
│   └── pricing.json
├── data/
│   └── appliances.json
├── docs/
│   └── CONTRACT.md
├── results/                  # generated figures and analysis.md
├── src/
│   ├── constraints.py
│   ├── experiments.py
│   ├── plots.py
│   ├── data/
│   │   └── collect.py
│   ├── gui/
│   │   └── app.py
│   └── optimization/
│       ├── config.py
│       ├── evaluator.py
│       ├── operators.py
│       ├── ga.py
│       ├── memetic.py
│       └── overrides.py
└── tests/
    ├── test_model.py
    ├── test_algorithms.py
    └── test_app_logic.py
```