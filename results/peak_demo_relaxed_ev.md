# Illustrative peak-shaving demonstration — relaxed EV window

**This is NOT the frozen instance.** It is an experiment-only profile created in memory by widening the EV charger window from `latest_end=9` to `latest_end=17` and, for this illustration only, raising `W_PEAK` from `1.0` to `10.0` so the coordinated EV move is reachable. The frozen evaluator, `docs/CONTRACT.md`, `data/processed/appliances.json` and `config/pricing.json` are untouched.

## Frozen-instance result (for contrast)

- EV-only lower bound on net peak: **7.50 kW**.
- Observed baseline/optimised peak on the frozen instance: **7.50 kW**.
- The frozen 7 kW EV must occupy four slots in 0..8, where solar is zero or weak, so at least one EV slot has net import 7 + 0.5 = 7.5 kW. No schedule can reduce the frozen peak below 7.5 kW.

## Relaxed-window experiment (GA)

- Seed: 0, budget: 2000 evaluations.
- EV window: `latest_end=17` (experiment only).
- EV-only lower bound on net peak: 4.70 kW.
- Baseline peak: 7.50 kW.
- Optimised peak: 4.70 kW.
- Peak reduction: 37.33%.
- Baseline cost: 41.76.
- Optimised cost: 23.80.
- Cost saving: 43.01%.
- Feasible: True.
- Chromosome: `[8, 15, 16, 15, 11, 14, 13, 12, 10, 9]`.

All numbers above were produced by the final code run. They are reported only to illustrate peak shaving and are not results for the frozen instance.
