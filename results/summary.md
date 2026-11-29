# GA vs MA comparison

Price scenario: `tou`. Seeds per cell: 30. Lower objective is better (objective = cost + peak + penalty).

Baseline schedule: objective 49.264, cost 41.764, peak 7.500.
Best objective found in any run: 27.600.

## Mean results per budget

| Budget | Algorithm | Mean objective | Std | Mean cost | Mean peak | Seeds at best |
|---|---|---|---|---|---|---|
| 100 | GA | 29.958 | 1.386 | 22.458 | 7.500 | 1/30 |
| 100 | MA | 28.526 | 0.868 | 21.026 | 7.500 | 5/30 |
| 250 | GA | 28.357 | 0.667 | 20.857 | 7.500 | 7/30 |
| 250 | MA | 28.055 | 0.603 | 20.555 | 7.500 | 16/30 |
| 500 | GA | 27.617 | 0.062 | 20.117 | 7.500 | 27/30 |
| 500 | MA | 27.681 | 0.226 | 20.181 | 7.500 | 25/30 |
| 1000 | GA | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 |
| 1000 | MA | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 |
| 5000 | GA | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 |
| 5000 | MA | 27.600 | 0.000 | 20.100 | 7.500 | 30/30 |

## MA vs GA on the same seed

| Budget | MA better | Tie | MA worse |
|---|---|---|---|
| 100 | 24 | 1 | 5 |
| 250 | 19 | 6 | 5 |
| 500 | 2 | 23 | 5 |
| 1000 | 0 | 30 | 0 |
| 5000 | 0 | 30 | 0 |
