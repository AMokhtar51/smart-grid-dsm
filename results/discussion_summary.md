# One-factor-at-a-time experiments

Budget per run: 1000 evaluations. Seeds per setting: 30.
Every experiment changes one factor and keeps all other parameters at their defaults. All numbers below come from the final code run.

## Parent Selection

| Setting | Mean objective | Std | Mean cost | Mean peak | Feasible | Mean evals |
|---|---|---|---|---|---|---|
| tournament | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |
| roulette | 27.737 | 0.284 | 20.237 | 7.500 | 30/30 | 1000.0 |
| rank | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |

## Crossover

| Setting | Mean objective | Std | Mean cost | Mean peak | Feasible | Mean evals |
|---|---|---|---|---|---|---|
| one_point | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |
| two_point | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |
| uniform | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |

## Mutation

| Setting | Mean objective | Std | Mean cost | Mean peak | Feasible | Mean evals |
|---|---|---|---|---|---|---|
| random_reset | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |
| shift | 27.650 | 0.190 | 20.150 | 7.500 | 30/30 | 1000.0 |
| swap | 27.602 | 0.013 | 20.102 | 7.500 | 30/30 | 1000.0 |

## Population Size

| Setting | Mean objective | Std | Mean cost | Mean peak | Feasible | Mean evals |
|---|---|---|---|---|---|---|
| 20 | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |
| 50 | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |
| 100 | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |

## Survivor Selection

| Setting | Mean objective | Std | Mean cost | Mean peak | Feasible | Mean evals |
|---|---|---|---|---|---|---|
| generational | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |
| mu_plus_lambda | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |

## Elitism

| Setting | Mean objective | Std | Mean cost | Mean peak | Feasible | Mean evals |
|---|---|---|---|---|---|---|
| 0 | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |
| 2 | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |
| 5 | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |

## Local Search

| Setting | Mean objective | Std | Mean cost | Mean peak | Feasible | Mean evals |
|---|---|---|---|---|---|---|
| GA | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |
| MA | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 | 1000.0 |
