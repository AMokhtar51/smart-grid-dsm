# Analysis of results

Genetic algorithm (GA) versus memetic algorithm (MA: the GA plus hill climbing) on the smart-grid scheduling problem. Regenerate with `python3 -m src.experiments all`.

Configuration: 30 seeds (`0..29`), convergence budget `2000`, discussion budgets `[250, 500, 1000]`, population size `50`, local search top-k `2`, max shift `3`, max evals/call `70`, LS budget fraction `0.4`.

## 1. Application of the GA and the MA

Both algorithms ran on 30 seeds with a budget of 2000 evaluations. Objective = cost + 10 * peak + 1000 * violations; lower is better.

| Algorithm | Mean objective ± std | Best | Worst | Mean cost | Mean peak | Mean violations | Mean time (s) |
|---|---|---|---|---|---|---|---|
| GA | 79.0485 ± 10.0375 | 71.8690 | 95.1000 | 23.9818 | 5.5067 | 0.000 | 0.0534 |
| MA | 78.0013 ± 9.0831 | 71.8690 | 95.1000 | 24.2013 | 5.3800 | 0.000 | 0.0472 |

With the same seed, the MA beat the GA on 15 of 30 seeds, tied on 6 and lost on 9.

The best schedule found cuts cost from 69.964 to 24.869 (64.5% lower) and peak from 9.869 kW to 4.700 kW (52.4% lower) compared with the naive baseline.

### Performance across generations

![GA convergence](convergence_ga.png)

![MA convergence](convergence_ma.png)

![GA vs MA](convergence_compare.png)

### Best schedule: before and after

![Load profiles](profiles_tou.png)

![Savings summary](savings_summary.png)

## 2. Discussion and analysis of results

One factor changes at a time and everything else stays at the default. Seeds: 30. Budgets: [250, 500, 1000]. Table cells are the mean ± std of the best objective across seeds (lower is better); bold is the best setting in that column. A difference is called clear when the gap between the default's mean and the best setting's mean is larger than the larger of their standard deviations.

### Summary at budget 1000

| Factor | Algorithm | Default | Best setting | Improvement over default | Clear? | Mean time @1000 (s) |
|---|---|---|---|---|---|---|
| Parents' selection | GA | tournament | rank | 2.1% | no | 0.0274 |
| Parents' selection | MA | tournament | roulette | 1.1% | no | 0.0228 |
| Crossover | GA | one_point | uniform | 6.1% | no | 0.0264 |
| Crossover | MA | one_point | one_point | - | - | 0.0217 |
| Mutation method | GA | random_reset | swap | 6.9% | no | 0.0287 |
| Mutation method | MA | random_reset | swap | 4.9% | no | 0.0224 |
| Mutation rate | GA | 0.1 | 0.2 | 4.0% | no | 0.0269 |
| Mutation rate | MA | 0.1 | 0.2 | 3.1% | no | 0.0219 |
| Population size | GA | 50 | 100 | 5.7% | no | 0.0266 |
| Population size | MA | 50 | 100 | 3.2% | no | 0.0221 |
| Local search | MA | GA (no local search) | MA max_shift=1 | 3.8% | no | 0.0212 |
| Survivors' selection | GA | generational | steady_state | 2.4% | no | 0.0284 |
| Survivors' selection | MA | generational | generational | - | - | 0.0208 |
| Elitism | GA | 2 | 5 | 5.4% | no | 0.0257 |
| Elitism | MA | 2 | 2 | - | - | 0.0215 |

### Parents' selection

![Parents' selection](discussion_parent_selection.png)

**GA**: at budget 1000, rank is best, 2.1% lower than tournament (within the seed-to-seed spread).

| Setting | Budget 250 | Budget 500 | Budget 1000 | Mean time @1000 (s) |
|---|---|---|---|---|
| tournament (default) | 90.7817 ± 7.3580 | 85.2754 ± 7.8190 | 81.4408 ± 9.6495 | 0.0259 |
| roulette | 92.1811 ± 6.3619 | 86.5746 ± 5.2452 | 81.6809 ± 5.3822 | 0.0277 |
| rank | **89.6157 ± 6.7363** | **84.4347 ± 5.9253** | **79.6983 ± 6.5851** | 0.0274 |

**MA**: at budget 1000, roulette is best, 1.1% lower than tournament (within the seed-to-seed spread).

| Setting | Budget 250 | Budget 500 | Budget 1000 | Mean time @1000 (s) |
|---|---|---|---|---|
| tournament (default) | **88.5133 ± 8.5877** | 83.2346 ± 8.9686 | 79.1040 ± 8.4354 | 0.0219 |
| roulette | 88.6270 ± 7.9108 | 84.8890 ± 8.0665 | **78.1982 ± 6.7489** | 0.0228 |
| rank | 88.9715 ± 8.3087 | **82.4598 ± 6.8469** | 78.3401 ± 6.9114 | 0.0232 |

### Crossover

![Crossover](discussion_crossover.png)

**GA**: at budget 1000, uniform is best, 6.1% lower than one_point (within the seed-to-seed spread).

| Setting | Budget 250 | Budget 500 | Budget 1000 | Mean time @1000 (s) |
|---|---|---|---|---|
| one_point (default) | 90.7817 ± 7.3580 | 85.2754 ± 7.8190 | 81.4408 ± 9.6495 | 0.0258 |
| two_point | **87.9664 ± 6.9941** | 82.0135 ± 7.0001 | 78.1814 ± 7.3368 | 0.0342 |
| uniform | 88.2598 ± 6.2307 | **81.6508 ± 5.3270** | **76.4397 ± 6.0387** | 0.0264 |

**MA**: at budget 1000, the default (one_point) is the best setting.

| Setting | Budget 250 | Budget 500 | Budget 1000 | Mean time @1000 (s) |
|---|---|---|---|---|
| one_point (default) | 88.5133 ± 8.5877 | 83.2346 ± 8.9686 | **79.1040 ± 8.4354** | 0.0217 |
| two_point | 89.1627 ± 8.4319 | **81.8741 ± 8.3310** | 79.1297 ± 8.9656 | 0.0219 |
| uniform | **87.9645 ± 8.0087** | 83.2687 ± 7.8672 | 79.4032 ± 8.0970 | 0.0212 |

### Mutation method

![Mutation method](discussion_mutation.png)

**GA**: at budget 1000, swap is best, 6.9% lower than random_reset (within the seed-to-seed spread).

| Setting | Budget 250 | Budget 500 | Budget 1000 | Mean time @1000 (s) |
|---|---|---|---|---|
| random_reset (default) | 90.7817 ± 7.3580 | 85.2754 ± 7.8190 | 81.4408 ± 9.6495 | 0.0252 |
| shift | 90.3117 ± 6.1223 | 86.2510 ± 8.0550 | 83.1409 ± 9.1290 | 0.0256 |
| swap | **86.8914 ± 6.7177** | **80.8079 ± 7.3761** | **75.8351 ± 5.8459** | 0.0287 |

**MA**: at budget 1000, swap is best, 4.9% lower than random_reset (within the seed-to-seed spread).

| Setting | Budget 250 | Budget 500 | Budget 1000 | Mean time @1000 (s) |
|---|---|---|---|---|
| random_reset (default) | 88.5133 ± 8.5877 | 83.2346 ± 8.9686 | 79.1040 ± 8.4354 | 0.0210 |
| shift | 88.7391 ± 8.5483 | 85.3442 ± 9.4212 | 81.9547 ± 9.2223 | 0.0210 |
| swap | **88.0430 ± 7.8284** | **79.7665 ± 7.0536** | **75.2300 ± 6.2946** | 0.0224 |

### Mutation rate

![Mutation rate](discussion_mutation_rate.png)

**GA**: at budget 1000, 0.2 is best, 4.0% lower than 0.1 (within the seed-to-seed spread).

| Setting | Budget 250 | Budget 500 | Budget 1000 | Mean time @1000 (s) |
|---|---|---|---|---|
| 0.01 | 89.2210 ± 7.2153 | 86.0299 ± 8.2621 | 84.1720 ± 8.5684 | 0.0250 |
| 0.05 | 89.5598 ± 7.8256 | 84.9329 ± 8.9132 | 81.5616 ± 9.4068 | 0.0275 |
| 0.1 (default) | 90.7817 ± 7.3580 | 85.2754 ± 7.8190 | 81.4408 ± 9.6495 | 0.0281 |
| 0.2 | 88.9159 ± 6.7151 | **82.7623 ± 7.4916** | **78.2186 ± 6.7525** | 0.0269 |
| 0.4 | **88.8228 ± 5.6355** | 84.4521 ± 4.8453 | 80.1717 ± 3.5980 | 0.0285 |

**MA**: at budget 1000, 0.2 is best, 3.1% lower than 0.1 (within the seed-to-seed spread).

| Setting | Budget 250 | Budget 500 | Budget 1000 | Mean time @1000 (s) |
|---|---|---|---|---|
| 0.01 | 88.8943 ± 8.2679 | 83.7109 ± 9.3637 | 81.3397 ± 9.3409 | 0.0215 |
| 0.05 | 88.3896 ± 8.1474 | 84.9381 ± 8.7208 | 81.9096 ± 9.7780 | 0.0219 |
| 0.1 (default) | 88.5133 ± 8.5877 | 83.2346 ± 8.9686 | 79.1040 ± 8.4354 | 0.0223 |
| 0.2 | 87.3784 ± 7.5833 | 81.8390 ± 7.5817 | **76.6176 ± 5.4498** | 0.0219 |
| 0.4 | **87.3753 ± 7.3353** | **80.9012 ± 6.2834** | 78.0235 ± 5.8119 | 0.0229 |

### Population size

![Population size](discussion_population_size.png)

**GA**: at budget 1000, 100 is best, 5.7% lower than 50 (within the seed-to-seed spread).

| Setting | Budget 250 | Budget 500 | Budget 1000 | Mean time @1000 (s) |
|---|---|---|---|---|
| 10 | 90.9957 ± 7.7014 | 89.9852 ± 8.3170 | 89.8787 ± 8.2810 | 0.0265 |
| 20 | **86.1824 ± 7.7571** | 84.3527 ± 8.8219 | 83.1377 ± 9.6099 | 0.0264 |
| 50 (default) | 90.7817 ± 7.3580 | 85.2754 ± 7.8190 | 81.4408 ± 9.6495 | 0.0256 |
| 100 | 89.8886 ± 7.2278 | **82.3384 ± 5.2735** | **76.8136 ± 3.4942** | 0.0266 |

**MA**: at budget 1000, 100 is best, 3.2% lower than 50 (within the seed-to-seed spread).

| Setting | Budget 250 | Budget 500 | Budget 1000 | Mean time @1000 (s) |
|---|---|---|---|---|
| 10 | 88.6436 ± 9.1924 | 86.2826 ± 9.4602 | 82.5877 ± 10.2231 | 0.0314 |
| 20 | 88.7777 ± 8.2083 | 84.8905 ± 9.8969 | 82.4036 ± 10.1121 | 0.0234 |
| 50 (default) | 88.5133 ± 8.5877 | 83.2346 ± 8.9686 | 79.1040 ± 8.4354 | 0.0273 |
| 100 | **84.8169 ± 8.0828** | **81.4322 ± 7.4154** | **76.5811 ± 4.7880** | 0.0221 |

### Local search

![Local search](discussion_local_search.png)

**MA**: at budget 1000, MA max_shift=1 is best, 3.8% lower than GA (no local search) (within the seed-to-seed spread).

| Setting | Budget 250 | Budget 500 | Budget 1000 | Mean time @1000 (s) |
|---|---|---|---|---|
| GA (no local search) (default) | 90.7817 ± 7.3580 | 85.2754 ± 7.8190 | 81.4408 ± 9.6495 | 0.0260 |
| MA default | 88.5133 ± 8.5877 | 83.2346 ± 8.9686 | 79.1040 ± 8.4354 | 0.0211 |
| MA top_k=1 | **87.3542 ± 8.7918** | **82.2304 ± 7.7554** | 78.4679 ± 7.3352 | 0.0222 |
| MA top_k=5 | 88.5133 ± 8.5877 | 82.8440 ± 8.6094 | 78.7878 ± 7.4868 | 0.0217 |
| MA max_shift=1 | 88.0311 ± 7.8026 | 83.9247 ± 8.0771 | **78.3509 ± 7.2063** | 0.0212 |
| MA max_shift=5 | 87.5917 ± 9.0023 | 83.3984 ± 10.0387 | 80.4621 ± 10.2406 | 0.0209 |
| MA no group shift | 88.7524 ± 8.9300 | 83.5720 ± 9.4261 | 79.4159 ± 8.1630 | 0.0217 |

### Survivors' selection

![Survivors' selection](discussion_survivor_selection.png)

**GA**: at budget 1000, steady_state is best, 2.4% lower than generational (within the seed-to-seed spread).

| Setting | Budget 250 | Budget 500 | Budget 1000 | Mean time @1000 (s) |
|---|---|---|---|---|
| generational (default) | 90.7817 ± 7.3580 | 85.2754 ± 7.8190 | 81.4408 ± 9.6495 | 0.0254 |
| mu_plus_lambda | **88.7928 ± 7.5700** | 84.3615 ± 7.3695 | 80.1552 ± 7.8198 | 0.0254 |
| steady_state | 88.8507 ± 7.7786 | **84.1776 ± 7.2159** | **79.4781 ± 7.4367** | 0.0284 |

**MA**: at budget 1000, the default (generational) is the best setting.

| Setting | Budget 250 | Budget 500 | Budget 1000 | Mean time @1000 (s) |
|---|---|---|---|---|
| generational (default) | 88.5133 ± 8.5877 | **83.2346 ± 8.9686** | **79.1040 ± 8.4354** | 0.0208 |
| mu_plus_lambda | **88.4691 ± 8.6121** | 84.1838 ± 9.7669 | 80.9466 ± 9.2202 | 0.0208 |
| steady_state | 88.4691 ± 8.6121 | 83.9037 ± 9.4586 | 81.0960 ± 9.2967 | 0.0227 |

### Elitism

![Elitism](discussion_elitism.png)

**GA**: at budget 1000, 5 is best, 5.4% lower than 2 (within the seed-to-seed spread).

| Setting | Budget 250 | Budget 500 | Budget 1000 | Mean time @1000 (s) |
|---|---|---|---|---|
| 0 | 90.2443 ± 7.2451 | 86.8681 ± 6.5984 | 83.0126 ± 7.9895 | 0.0260 |
| 1 | 89.9767 ± 7.3443 | 84.9331 ± 7.6834 | 79.3201 ± 8.5110 | 0.0260 |
| 2 (default) | 90.7817 ± 7.3580 | 85.2754 ± 7.8190 | 81.4408 ± 9.6495 | 0.0253 |
| 5 | **88.2541 ± 6.5285** | **81.8917 ± 7.5270** | **77.0791 ± 6.7949** | 0.0257 |

**MA**: at budget 1000, the default (2) is the best setting.

| Setting | Budget 250 | Budget 500 | Budget 1000 | Mean time @1000 (s) |
|---|---|---|---|---|
| 0 | 88.5072 ± 8.6277 | 83.9125 ± 9.4906 | 79.4109 ± 9.0137 | 0.0211 |
| 1 | **88.4736 ± 8.3432** | 84.1773 ± 9.2143 | 80.3068 ± 9.0354 | 0.0218 |
| 2 (default) | 88.5133 ± 8.5877 | **83.2346 ± 8.9686** | **79.1040 ± 8.4354** | 0.0215 |
| 5 | 88.8266 ± 8.2691 | 84.4609 ± 9.3133 | 80.3840 ± 10.1457 | 0.0214 |
