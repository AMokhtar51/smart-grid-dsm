# MA local-search before/after (final instance, tou, 30 seeds, budget 2000)

Before = commit 72d7b2a implementation: polishes the top-k population positions and skips already polished chromosomes; no group shift; no skip counter.
After = current implementation: scans the sorted population for the first k unpolished individuals, adds whole-appliance group shifts, and returns ls_calls/ls_evaluations/ls_skips.
The comparison is descriptive: the two variants differ in more than one mechanism, and no p-value is claimed.

| Variant | Median objective | Mean objective | Best objective | Total LS calls | Median LS calls | Median LS evaluations | Mean LS share of budget | Mean cost | Mean peak | Total violations | Mean seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| before | 72.5160 | 76.7771 | 71.8690 | 158 | 5.0 | 726.5 | 0.362 | 24.6438 | 5.2133 | 0 | 0.073 |
| after | 73.8710 | 78.0609 | 71.8690 | 351 | 11.5 | 1710.0 | 0.852 | 24.8609 | 5.3200 | 0 | 0.062 |

The after run also records skip events when the scan passes an already-polished chromosome.
Raw per-seed data: `results/ma_before_after.csv`.
