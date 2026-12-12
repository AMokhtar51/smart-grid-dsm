# Analysis of results

Genetic algorithm (GA) versus memetic algorithm (MA: the GA plus hill climbing) on the smart-grid scheduling problem. Regenerate with `python -m src.experiments all`.

## 1. Application of the GA and the MA

Both algorithms ran on 3 seeds with a budget of 250 evaluations. Objective = cost + 10 * peak + 1000 * violations; lower is better.

| Algorithm | Mean objective ± std | Best | Worst | Mean cost | Mean peak | Mean violations |
|---|---|---|---|---|---|---|
| GA | 95.6013 ± 3.3291 | 91.8100 | 98.0470 | 25.2680 | 7.0333 | 0.000 |
| MA | 91.6473 ± 9.7408 | 80.4100 | 97.6850 | 23.9807 | 6.7667 | 0.000 |

With the same seed, the MA beat the GA on 2 of 3 seeds, tied on 0 and lost on 1.

The best schedule found cuts cost from 69.964 to 27.410 (60.8% lower) and peak from 9.869 kW to 5.300 kW (46.3% lower) compared with the naive baseline.

### Performance across generations

![GA convergence](convergence_ga.png)

![MA convergence](convergence_ma.png)

![GA vs MA](convergence_compare.png)

### Best schedule: before and after

![Load profiles](profiles_tou.png)

## 2. Discussion and analysis of results

One factor changes at a time and everything else stays at the default. Seeds: 3. Budgets: [100, 250]. Table cells are the mean ± std of the best objective across seeds (lower is better); bold is the best setting in that column. A difference is called clear when the gap between the default's mean and the best setting's mean is larger than the larger of their standard deviations.

### Summary at budget 250

| Factor | Algorithm | Default | Best setting | Improvement over default | Clear? |
|---|---|---|---|---|---|
| Parents' selection | GA | tournament | rank | 3.1% | no |
| Parents' selection | MA | tournament | tournament | - | - |
| Crossover | GA | one_point | two_point | 14.1% | yes |
| Crossover | MA | one_point | one_point | - | - |
| Mutation method | GA | random_reset | swap | 7.4% | no |
| Mutation method | MA | random_reset | random_reset | - | - |
| Mutation rate | GA | 0.1 | 0.2 | 13.1% | yes |
| Mutation rate | MA | 0.1 | 0.01 | 0.0% | no |
| Population size | GA | 50 | 20 | 15.2% | yes |
| Population size | MA | 50 | 100 | 7.2% | no |
| Local search | MA | GA (no local search) | MA max_shift=5 | 7.5% | no |
| Survivors' selection | GA | generational | mu_plus_lambda | 11.7% | yes |
| Survivors' selection | MA | generational | generational | - | - |
| Elitism | GA | 2 | 5 | 5.2% | yes |
| Elitism | MA | 2 | 0 | 0.0% | no |

### Parents' selection

![Parents' selection](discussion_parent_selection.png)

**GA**: at budget 250, rank is best, 3.1% lower than tournament (within the seed-to-seed spread).

| Setting | Budget 100 | Budget 250 |
|---|---|---|
| tournament (default) | 96.9733 ± 2.9766 | 95.6013 ± 3.3291 |
| roulette | 98.0363 ± 2.6798 | 94.0303 ± 3.6493 |
| rank | **93.5040 ± 9.8911** | **92.6503 ± 9.3205** |

**MA**: at budget 250, the default (tournament) is the best setting.

| Setting | Budget 100 | Budget 250 |
|---|---|---|
| tournament (default) | **91.9703 ± 9.7521** | **91.6473 ± 9.7408** |
| roulette | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |
| rank | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |

### Crossover

![Crossover](discussion_crossover.png)

**GA**: at budget 250, two_point is best, 14.1% lower than one_point (a clear difference).

| Setting | Budget 100 | Budget 250 |
|---|---|---|
| one_point (default) | 96.9733 ± 2.9766 | 95.6013 ± 3.3291 |
| two_point | **94.5257 ± 7.4891** | **82.1020 ± 1.7741** |
| uniform | 98.6067 ± 1.1768 | 91.9630 ± 7.5525 |

**MA**: at budget 250, the default (one_point) is the best setting.

| Setting | Budget 100 | Budget 250 |
|---|---|---|
| one_point (default) | **91.9703 ± 9.7521** | **91.6473 ± 9.7408** |
| two_point | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |
| uniform | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |

### Mutation method

![Mutation method](discussion_mutation.png)

**GA**: at budget 250, swap is best, 7.4% lower than random_reset (within the seed-to-seed spread).

| Setting | Budget 100 | Budget 250 |
|---|---|---|
| random_reset (default) | 96.9733 ± 2.9766 | 95.6013 ± 3.3291 |
| shift | **91.7167 ± 9.1706** | 89.3070 ± 7.6731 |
| swap | 97.7143 ± 3.2325 | **88.5113 ± 8.1112** |

**MA**: at budget 250, the default (random_reset) is the best setting.

| Setting | Budget 100 | Budget 250 |
|---|---|---|
| random_reset (default) | **91.9703 ± 9.7521** | **91.6473 ± 9.7408** |
| shift | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |
| swap | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |

### Mutation rate

![Mutation rate](discussion_mutation_rate.png)

**GA**: at budget 250, 0.2 is best, 13.1% lower than 0.1 (a clear difference).

| Setting | Budget 100 | Budget 250 |
|---|---|---|
| 0.01 | 97.1727 ± 2.9286 | 90.9263 ± 9.6425 |
| 0.05 | 96.3837 ± 2.5970 | 88.4797 ± 5.5411 |
| 0.1 (default) | 96.9733 ± 2.9766 | 95.6013 ± 3.3291 |
| 0.2 | **94.8707 ± 8.1431** | **83.1030 ± 4.4408** |
| 0.4 | 98.5160 ± 1.2702 | 86.0140 ± 4.5324 |

**MA**: at budget 250, 0.01 is best, 0.0% lower than 0.1 (within the seed-to-seed spread).

| Setting | Budget 100 | Budget 250 |
|---|---|---|
| 0.01 | **91.9703 ± 9.7521** | **91.6473 ± 9.7408** |
| 0.05 | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |
| 0.1 (default) | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |
| 0.2 | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |
| 0.4 | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |

### Population size

![Population size](discussion_population_size.png)

**GA**: at budget 250, 20 is best, 15.2% lower than 50 (a clear difference).

| Setting | Budget 100 | Budget 250 |
|---|---|---|
| 10 | **88.5673 ± 12.0953** | 82.7827 ± 11.2308 |
| 20 | 92.1793 ± 6.6316 | **81.0810 ± 2.4014** |
| 50 (default) | 96.9733 ± 2.9766 | 95.6013 ± 3.3291 |
| 100 | 96.7090 ± 4.0566 | 88.5270 ± 7.3392 |

**MA**: at budget 250, 100 is best, 7.2% lower than 50 (within the seed-to-seed spread).

| Setting | Budget 100 | Budget 250 |
|---|---|---|
| 10 | 94.2753 ± 8.0855 | 90.3140 ± 12.2355 |
| 20 | 93.5283 ± 7.3724 | 90.2337 ± 12.1610 |
| 50 (default) | **91.9703 ± 9.7521** | 91.6473 ± 9.7408 |
| 100 | 96.7090 ± 4.0566 | **85.0223 ± 10.3863** |

### Local search

![Local search](discussion_local_search.png)

**MA**: at budget 250, MA max_shift=5 is best, 7.5% lower than GA (no local search) (within the seed-to-seed spread).

| Setting | Budget 100 | Budget 250 |
|---|---|---|
| GA (no local search) (default) | 96.9733 ± 2.9766 | 95.6013 ± 3.3291 |
| MA default | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |
| MA top_k=1 | 91.9703 ± 9.7521 | 91.0523 ± 9.2287 |
| MA top_k=5 | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |
| MA max_shift=1 | 94.2920 ± 5.6393 | 91.3470 ± 8.9454 |
| MA max_shift=5 | 93.6213 ± 8.2376 | **88.4773 ± 13.8957** |
| MA no group shift | **91.8703 ± 9.9253** | 91.6473 ± 9.7408 |

### Survivors' selection

![Survivors' selection](discussion_survivor_selection.png)

**GA**: at budget 250, mu_plus_lambda is best, 11.7% lower than generational (a clear difference).

| Setting | Budget 100 | Budget 250 |
|---|---|---|
| generational (default) | **96.9733 ± 2.9766** | 95.6013 ± 3.3291 |
| mu_plus_lambda | 96.9733 ± 2.9766 | **84.3917 ± 9.4265** |
| steady_state | 96.9733 ± 2.9766 | 84.3917 ± 9.4265 |

**MA**: at budget 250, the default (generational) is the best setting.

| Setting | Budget 100 | Budget 250 |
|---|---|---|
| generational (default) | **91.9703 ± 9.7521** | **91.6473 ± 9.7408** |
| mu_plus_lambda | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |
| steady_state | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |

### Elitism

![Elitism](discussion_elitism.png)

**GA**: at budget 250, 5 is best, 5.2% lower than 2 (a clear difference).

| Setting | Budget 100 | Budget 250 |
|---|---|---|
| 0 | **96.9733 ± 2.9766** | 95.9090 ± 1.6470 |
| 1 | 96.9733 ± 2.9766 | 94.1233 ± 5.2779 |
| 2 (default) | 96.9733 ± 2.9766 | 95.6013 ± 3.3291 |
| 5 | 96.9733 ± 2.9766 | **90.6463 ± 2.8931** |

**MA**: at budget 250, 0 is best, 0.0% lower than 2 (within the seed-to-seed spread).

| Setting | Budget 100 | Budget 250 |
|---|---|---|
| 0 | **91.9703 ± 9.7521** | **91.6473 ± 9.7408** |
| 1 | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |
| 2 (default) | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |
| 5 | 91.9703 ± 9.7521 | 91.6473 ± 9.7408 |
