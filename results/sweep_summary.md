# W_PEAK sweep

EV-only minimum net peak by exhaustive enumeration: 4.7000 kW. This is a lower bound; all other appliances are ignored. It is validation, not an optimisation competitor.

| W_PEAK | Algorithm | Runs at bound | Median cost | Median peak | Mean interruptions (EV) | Mean interruptions (WH) | Runs with any interruption |
|---|---|---|---|---|---|---|---|
| 1 | GA | 0/30 | 20.1000 | 7.5000 | 0.93 | 0.73 | 25/30 |
| 1 | MA | 0/30 | 21.0000 | 7.5000 | 1.93 | 0.90 | 30/30 |
| 2 | GA | 0/30 | 20.1000 | 7.5000 | 1.00 | 0.80 | 27/30 |
| 2 | MA | 1/30 | 20.9000 | 7.5000 | 1.77 | 1.03 | 30/30 |
| 5 | GA | 10/30 | 24.8690 | 5.6500 | 0.83 | 1.17 | 29/30 |
| 5 | MA | 6/30 | 23.2190 | 6.7500 | 1.27 | 1.23 | 30/30 |
| 10 | GA | 15/30 | 26.0240 | 4.8735 | 0.77 | 1.17 | 28/30 |
| 10 | MA | 11/30 | 25.7085 | 5.3000 | 1.00 | 1.37 | 30/30 |

Chosen rule: no W_PEAK reached the bound on more than half of all runs, so the fallback chose the weight with the most runs at the bound: W_PEAK = 10 (26/60 runs).