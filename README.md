# Smart Grid Demand Side Management

Schedule four home appliances over 24 hourly slots under flat, time-of-use, or
spiky prices, with solar generation and a 10 kW household cap. Two algorithms
are compared: a genetic algorithm (GA) and a memetic algorithm (MA, GA plus
local search). Exhaustive enumeration is used only to validate a peak lower
bound, not as a third optimiser.

## Quick start

```sh
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
```

Run the experiment suite and regenerate every figure from saved CSVs:

```sh
python -m src.experiments benchmark
python -m src.experiments discussion
python -m src.experiments sweep
python -m src.experiments convergence
python -m src.plots
```

Launch the Streamlit interface:

```sh
streamlit run src/gui/app.py
```

## Instance

| appliance | power_kw | duration_slots | interruptible | window | baseline |
|---|---|---|---|---|---|
| washing_machine | 0.369 | 2 | no | 08-22 | 18 |
| dishwasher | 0.747 | 2 | no | 12-23 | 20 |
| ev_charger | 7.0 | 4 | yes (1-slot chunks) | 00-20 | 16 |
| water_heater | 2.0 | 3 | yes (1-slot chunks) | 05-22 | 18 |

`latest_end` is exclusive. There are 9 genes and 102,190,400,000 possible
start-time combinations. Washing-machine and dishwasher power/duration come
from REFIT House 2 (Zenodo 5063428, CC BY 4.0; 350 and 487 cycles). The EV
charger and water heater are not monitored in House 2, so their parameters are
hand-set; interruptibility is hand-set for all four appliances. Solar and base
load are illustrative hand-set profiles. Prices are in relative units per kWh.

## Objective

For each slot, net import is `max(0, appliance load + base load - solar)`.
The objective is

```text
cost + 10.0 * peak + 1000.0 * violations
```

Cost is `sum(net_import * price)` and peak is `max(net_import)`. Window
breaches and same-appliance chunk overlaps are violations; overlapping power is
counted once but the overlap itself is penalised. The household cap is 10 kW.
`W_PEAK = 10.0` was chosen by a 30-seed sweep over `{1, 2, 5, 10}` at budget
1000; no weight reached the 4.7 kW bound on a majority, so the fallback chose
the weight with the most bound-reaching runs. The rule depends on peak
achievement, not on which algorithm won. Full sweep table:
`results/sweep_summary.md`.

## Final results

At `W_PEAK = 10`, 30 seeds, budget 5000. Best found is not a certified cost
optimum; all 1080 benchmark runs were feasible.

| scenario | baseline cost | best cost | best peak | best objective | cost saving | peak saving |
|---|---|---|---|---|---|---|
| flat | 40.832 | 24.669 | 4.7 kW | 71.669 | 39.58% | 52.38% |
| tou | 69.964 | 24.869 | 4.7 kW | 71.869 | 64.45% | 52.38% |
| spiky | 84.952 | 28.869 | 4.7 kW | 75.869 | 66.02% | 52.38% |

All scenarios use the same baseline peak of 9.869 kW. The 4.7 kW peak is the
minimum possible for this instance: EV-only exhaustive enumeration gives a
4.7 kW lower bound, and feasible full-household schedules reach it.

## GA versus MA

At budget 5000, median objectives are identical for flat (71.716) and close for
tou (72.316 GA, 71.869 MA) and spiky (76.116 GA, 75.869 MA). The number of runs
at the 4.7 kW bound is 28/30 GA and 29/30 MA (flat), 22/30 and 24/30 (tou), and
26/30 and 28/30 (spiky).

Paired Wilcoxon comparisons with Holm correction show MA is significantly
better at budget 100 in all scenarios and at budget 250 for flat, but there is
no consistent advantage at budgets 1000-5000. At budget 5000 only flat remains
significant after correction (Holm p = 0.005455); tou (0.1262) and spiky
(0.06004) do not. MA's local search uses about 85-88% of the evaluation budget
at budgets 500-5000, leaving little room for population evolution. Full
corrected-p table: `docs/CONTRACT.md` and `results/benchmark_summary.md`.

The MA local-search evidence is recorded descriptively for 30 seeds at budget
2000 (tou): before the fix, median objective 72.516, 158 local-search calls,
36.2% mean budget share; after, median objective 73.871, 351 calls, 85.2% mean
share, with skip counters. The variants differ in more than one mechanism, so
no p-value is claimed and performance did not improve. See
`results/ma_before_after.md`.

## Interruptions and limitations

Interruptions are common: at `W_PEAK = 10`, 58/60 sweep runs contain one, EV is
split in 41/60, and the water heater in 53/60. The earlier design-intent claim
that a mid-range peak weight splits the EV charge is not supported. At the
4.7 kW bound, 25/26 runs split the water heater but only 12/26 split the EV,
and one bound-reaching schedule has no interruptions. The cost and peak
weights trade off: some low-cost runs use 7.5 kW peaks, while the objective at
`W_PEAK = 10` prefers 4.7 kW schedules.

## Layout

```text
README.md, requirements.txt, pytest.ini, docs/CONTRACT.md
config/pricing.json, data/appliances.json
src/constraints.py
src/optimization/{config,evaluator,operators,ga,memetic,overrides}.py
src/experiments.py, src/plots.py, src/gui/app.py, src/data/collect.py
tests/test_model.py, tests/test_algorithms.py, tests/test_app_logic.py
results/  generated CSVs, summaries, and figures
```

`python -m src.data.collect --house 2` downloads the cleaned REFIT CSV and
rebuilds `data/appliances.json`; it preserves the hand-set EV and water-heater
fields and the hand-set interruptibility flags. Running the optimiser, GUI,
tests, and plots does not need the download.

## Tests

```sh
python -m pytest
```

There are 42 tests covering constraints, baseline and 4.7 kW goldens,
violations, operators, deterministic GA/MA runs, local-search counters and
group shifts, override restoration, exact signed-rank and Holm helpers,
experiment output, GUI compute logic, and plot regeneration from saved CSVs.
