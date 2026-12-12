# Smart Grid Energy AI: Demand-Side Scheduling with a Genetic and a Memetic Algorithm

## Abstract

This report studies residential demand-side management (DSM) for four shiftable
appliances over 24 hourly slots. A schedule is encoded as one start slot per
job, and is scored by electricity cost, peak net import and constraint
violations under a 10 kW household cap. Two optimisers are compared: a genetic
algorithm (GA) and a memetic algorithm (MA) that adds a Lamarckian hill climber.
Across 30 seeds, both find schedules that cut cost by 64.5% and peak import by
52.4% relative to a naive baseline. The best
household peak, 4.7 kW, matches an independently enumerated lower bound. The MA
is clearly better at very small budgets but not consistently better at normal
budgets, because its local search consumes most of the shared evaluation budget.

## 1. Problem definition

### 1.1 Instance

Four appliances must each run for a fixed number of hourly slots inside a
per-appliance window (Table 1). Slot 0 is 00:00 and slot 23 is 23:00-24:00;
there is no midnight wrap. `latest_end` is exclusive, so a window `08-22`
allows starts up to and including slot 21 for a two-slot appliance.

| Appliance | Power (kW) | Duration (slots) | Interruptible | Window | Baseline start |
|---|---|---|---|---|---|
| Washing machine | 0.369 | 2 | no | 08-22 | 18 |
| Dishwasher | 0.747 | 2 | no | 12-23 | 20 |
| EV charger | 7.0 | 4 | yes (1-slot chunks) | 00-20 | 16 |
| Water heater | 2.0 | 3 | yes (1-slot chunks) | 05-22 | 18 |

Interruptible appliances are split into one-slot chunk jobs. This yields
`N_GENES = 9` genes and `102,190,400,000` possible start-time combinations. The
baseline is a plausible "switch on when convenient" schedule: it concentrates
the EV charger and water heater in the expensive evening peak.

Washing-machine and dishwasher power/duration are derived from REFIT House 2
[13]; the EV and water-heater parameters and all interruptibility flags are
hand-set because those loads are not monitored in that house. Solar generation
and base load are illustrative hand-set profiles. Prices are relative units per
kWh: time-of-use (0.5 off-peak, 1.0 standard, 2.0 evening peak).

### 1.2 Objective

For slot `h`, net grid import is

```text
net[h] = max(0, appliance_load[h] + base_load[h] - solar[h]).
```

The scalar objective (lower is better) is

```text
J = cost + W_PEAK * peak + W_PENALTY * violations,
cost = sum_h net[h] * price[h],   peak = max_h net[h].
```

The weights are `W_COST = 1.0`, `W_PEAK = 10.0` and `W_PENALTY = 1000.0`. Cost
and peak are in relative units and kW respectively; the penalty is large enough
that any feasible schedule outranks any infeasible one. The weighted sum is a
standard scalarisation of the cost-peak trade-off [12]; it does not prove a cost
optimum, only a best compromise for the chosen weight.

### 1.3 Constraints and assumptions

- Every gene must lie inside its job window.
- Chunks of the same interruptible appliance must not overlap.
- Net import must not exceed the 10 kW household cap.
- The evaluator never sorts or rewrites a chromosome; it only scores it.
- A non-integer gene is a violation and contributes no load.
- The optimisation is single-day and deterministic; no uncertainty in prices,
  solar or demand is modelled.
- Exhaustive enumeration is used only to certify a peak lower bound, not as a
  third optimiser.

`W_PEAK = 10.0` was not arbitrary. A 30-seed sweep over `{1, 2, 5, 10}` at
budget 1000 showed that no weight reached the 4.7 kW bound on more than half of
all runs, so the fallback rule selected the weight with the most bound-reaching
runs. The rule depends on peak achievement, not on which algorithm won. The
sweep table is in `results/analysis.md` and the trade-off is plotted in
`results/tradeoff_cost_peak.png`.

## 2. Literature review

Demand-side management and demand response change the timing of electricity use
to reduce cost, peak demand and stress on the grid [1], [2]. Price-based
programmes such as time-of-use and real-time pricing expose the trade-off
between shifting load to cheap hours and creating new peaks when many households
shift to the same hour [3]. Residential appliance scheduling is a combinatorial
problem: each appliance has a window, a duration and possibly interruptible
chunks, and the objective couples all jobs through the household load profile
[3], [14].

Genetic algorithms are a natural fit for such discrete scheduling problems
[4], [5]. A chromosome lists start times, crossover recombines parts of two
schedules, and mutation explores new start slots. Davis and Syswerda describe
the representation and operator choices that remain standard for scheduling
[6], [7]. The main design questions are how to keep children feasible, how to
select parents and survivors, and how to balance exploration against premature
convergence [11].

Memetic algorithms combine a population method with local improvement [8], [9].
The local search can be Lamarckian (the improved individual replaces the
original) or Baldwinian (the improvement guides selection but is not written
back). Hybrids of this kind are well studied for scheduling and combinatorial
optimisation [10]. The key practical issue is budget allocation: local search is
expensive, so a memetic algorithm can spend so many evaluations polishing
individuals that the population has little room to evolve [9], [11].

Residential scheduling can be written as a mixed-integer or dynamic program and
solved exactly for small instances [3], [14]. Exact formulations become
expensive as the number of appliances, interruption patterns and price tiers
grows, and they assume the model is known exactly. Metaheuristics such as GAs
trade an optimality guarantee for scalability and for the ability to optimise a
black-box penalty objective [5], [11]. This project takes that trade-off: the
instance is small enough to check a peak bound by enumeration, but the solver is
a GA/MA so the same code scales to more appliances.

This project uses that literature directly: a start-slot encoding, standard
parent/crossover/mutation/survivor options, a penalty-based evaluator, and a
Lamarckian hill climber that polishes only the best unpolished individuals so
that the shared evaluation budget remains explicit.

## 3. Encoding and fitness function

### 3.1 Chromosome representation

A chromosome is a flat list of integer start slots, one gene per job
(Figure 1). Uninterruptible appliances contribute one gene; an interruptible
appliance contributes one gene per one-slot chunk. Gene `i` is bounded by

```text
config.JOBS[i]["earliest_start"] <= gene[i] <= config.JOBS[i]["latest_start"],
latest_start = latest_end - duration_h.
```

For the shipped instance the genes are
`[WM, DW, EV0, EV1, EV2, EV3, WH0, WH1, WH2]`. This encoding was chosen because
it is direct (a gene is exactly the decision a user makes), it keeps the search
space finite and small enough for a GA, and it lets the evaluator remain a pure
function of the chromosome. A permutation encoding would not help: jobs are not
interchangeable, and windows differ. A binary on/off encoding over 24 slots
would create many redundant or infeasible patterns. Chunk genes for
interruptible appliances allow the optimiser to split a load without adding a
second representation.

![Chromosome encoding](figures/encoding.png)

*Figure 1. Start-slot chromosome with the baseline genes and per-gene bounds.*

### 3.2 Constraint handling: repair versus penalty

Two complementary mechanisms are used:

- **Repair/clamping in the operators.** Crossover children and mutated genes are
  clamped to the per-gene bounds before evaluation. This keeps the population
  feasible with respect to windows and avoids wasting evaluations on obviously
  invalid starts.
- **Penalty in the evaluator.** Window breaches, same-appliance chunk overlaps,
  non-integer genes and household-cap breaches are counted as violations and
  multiplied by `W_PENALTY = 1000`. The overlap is counted once for load and
  once as a violation, so an invalid schedule cannot hide its extra draw.

A pure repair scheme would need to resolve chunk overlaps and the household cap,
which is a combinatorial problem in itself. A pure penalty scheme would waste
many evaluations on invalid schedules. The hybrid keeps the common window
constraint cheap to satisfy while still allowing the search to cross infeasible
regions and penalising them heavily. The penalty weight is two orders of
magnitude above the largest realistic objective change, so a feasible schedule
with a slightly worse cost always beats an infeasible one.

### 3.3 Fitness

Fitness is the scalar objective `J` above. Cost captures the electricity bill,
peak captures the network benefit, and the penalty enforces feasibility. The
weights are centralised in `src/optimization/config.py`; no solver hard-codes
them. The peak weight was selected empirically (Section 1.3), and the penalty
weight is a feasibility barrier rather than a tuned performance parameter.

The evaluator is frozen and pinned by golden tests: baseline cost 69.964 (ToU),
peak 9.869 kW and zero violations. The feasible schedule
`[8, 14, 10, 11, 12, 13, 5, 6, 7]` has cost 28.2, peak 4.7 and objective 75.2.
These values are asserted in
`tests/test_model.py`, so the fitness seen by the optimiser and the fitness used
in the report are the same function.

## 4. Local search design

The MA uses a deterministic hill climber (`src/optimization/memetic.py`). Its
neighbourhood is:

- **Single-gene shift:** for each gene and each step in `{-3, -2, -1, +1, +2,
  +3}`, move that gene by the step if it stays inside its bounds.
- **Whole-appliance group shift:** for each interruptible appliance, move all of
  its chunk genes by the same step if every chunk stays in bounds. This
  preserves the gaps between chunks, so the appliance keeps its interruption
  pattern while moving in time.

The acceptance rule is first-improvement/opportunistic: the climber scans
neighbours, accepts any neighbour that improves the objective, updates the
current point immediately, and repeats until a full pass makes no improvement.
It does not accept equal-cost moves, which keeps the search monotone. The
stopping criteria are (i) no improving neighbour in a full pass and (ii) the
shared evaluation budget being exhausted. The budget is the same counter used
by the GA, so local-search evaluations are never free.

The strategy is **Lamarckian**: an improved chromosome replaces the original
individual in the population. Local search is applied every generation to the
first `LOCAL_SEARCH_TOP_K = 2` individuals in the sorted population that have
not already been polished. A `polished` set prevents repeated work on the same
genotype. This "top-k unpolished" rule is a compromise between polishing only
the elite (cheap but narrow) and polishing everyone (expensive and redundant).
The default maximum shift is 3 and group shift is enabled.

```text
for each generation:
    sort the population by objective
    polished_now = 0
    for each individual in sorted order:
        if polished_now == TOP_K or budget exhausted: break
        if individual already polished: skip
        repeat
            for each gene i and step in {-3,-2,-1,+1,+2,+3}:
                if gene i + step is in bounds:
                    evaluate; keep the move if the objective improves
            for each interruptible appliance and step in {-3,...,+3}:
                if all chunks stay in bounds:
                    shift all chunks by step; keep it if the objective improves
        until no improving move or budget exhausted
        mark the individual and its result as polished
        polished_now += 1
```

*Algorithm 1. Budgeted Lamarckian hill climber used by the MA.*

The design is justified by the instance: start slots are discrete and the
objective is piecewise linear in the load profile, so small shifts are the
cheapest meaningful move; whole-appliance shifts are needed because a single
chunk move can create an overlap or a new peak. In this instance a shift is also
exactly the move that can align an appliance with the midday solar window or
the 00-06 off-peak window, which is the intended solar/price alignment
mechanism. The MA flow is shown in Figure 2.

![MA control flow](figures/ma_flow.png)

*Figure 2. MA control flow. Local search sits between evaluation and
reproduction and shares the evaluation budget.*

## 5. Application of GA and MA

### 5.1 Pipeline

Both algorithms use the same initial population for a given seed, the same
evaluator and the same budget. The experiment pipeline is: load data and prices,
build jobs, evaluate candidate schedules, run GA or MA, keep the per-seed rows
in memory, then generate figures and the analysis tables from those rows in the
same run (Figure 3). No raw CSV files are stored; the GUI recomputes any single
run on demand.

The code is split into a small set of modules: `config` (instance and defaults),
the frozen `evaluator`, `operators` (selection, crossover, mutation),
`ga`/`memetic` (the two solvers), `overrides` (in-memory instance changes),
`experiments` (runner, statistics, summaries), `plots`, and the Streamlit GUI.
The 47-test suite covers the goldens, constraints, operators, deterministic
solver runs, local-search counters, override restoration, statistics helpers,
experiment figure outputs, GUI logic and figure generation.

![Experiment pipeline](figures/pipeline.png)

*Figure 3. Data-to-report pipeline.*

### 5.2 GA

The GA (Figure 4) uses tournament selection by default, one-point crossover,
random-reset mutation, generational survival and elitism of 2. Parent
selection, crossover, mutation and survivor selection are swappable options
(`tournament|roulette|rank`, `one_point|two_point|uniform`,
`random_reset|shift|swap`, `generational|mu_plus_lambda|steady_state`). Every
offspring is clamped to the gene bounds before evaluation. Per-generation
history records the best, mean and worst objective, the best and mean cost and
peak, the best-so-far cost/peak, and the evaluation count.

| Parameter | Default | Values studied |
|---|---|---|
| Population size | 50 | 10, 20, 100 |
| Tournament size | 3 | - |
| Elitism | 2 | 0, 1, 5 |
| Crossover rate | 0.8 | - |
| Mutation rate | 0.1 | 0.01, 0.05, 0.2, 0.4 |
| Parent selection | tournament | roulette, rank |
| Crossover | one-point | two-point, uniform |
| Mutation | random reset | shift, swap |
| Survivor selection | generational | mu+lambda, steady state |
| Local-search top-k (MA) | 2 | 1, 5 |
| Local-search max shift (MA) | 3 | 1, 5 |
| Group shift (MA) | on | off |

*Table 2. Solver defaults and the one-factor values studied.*

![GA control flow](figures/ga_flow.png)

*Figure 4. GA control flow.*

### 5.3 MA

The MA (Figure 2) is the same GA plus the hill climber of Section 4. It records
`ls_calls`, `ls_evaluations`, `ls_skips` and total `ls_time`, plus per-generation
local-search evaluations and time. The budget is shared: a local-search
evaluation reduces the number of offspring that can be evaluated.

### 5.4 Experiment matrix

The benchmark runs both algorithms on ToU prices, 30 seeds
(`0-29`) and budgets `100, 250, 500, 1000, 2000, 5000`. The discussion study
runs one-factor-at-a-time with 30 seeds and budgets `100, 250, 1000`,
varying parent selection, crossover, mutation method, mutation rate, population
size, elitism, survivor selection and local-search settings. The sweep varies
`W_PEAK` over `{1, 2, 5, 10}`. No raw rows are written to disk; one command
(`python -m src.experiments all`) reproduces the figures and
`results/analysis.md`. The per-generation
performance of both algorithms is plotted separately in Section 6.2
(Figures 10 and 11), with a shared-budget comparison in Figure 12.

## 6. Results and discussion

### 6.1 Baseline versus optimised schedules

Table 3 summarises the best schedule found at `W_PEAK = 10`, budget 5000, over
30 seeds. All benchmark runs were feasible. "Best" is the minimum-objective
run; lower-cost schedules with a higher peak also exist, and the cost is not a
certified optimum.

| Baseline cost | Cost of best schedule | Cost saving | Baseline peak | Peak of best schedule | Peak saving |
|---|---|---|---|---|---|
| 69.964 | 24.869 | 64.45% | 9.869 kW | 4.7 kW | 52.38% |

The 4.7 kW peak is the minimum possible for this instance. An EV-only
exhaustive enumeration gives a 4.7 kW lower bound (all other appliances
ignored), and feasible full-household schedules reach it. The saving is
therefore a genuine peak reduction, not an artefact of the baseline.

Figure 5 shows a concrete before/after example on tou prices. The optimised
schedule moves the EV charge into the midday solar window, puts the water heater
in the early-morning off-peak slots, and keeps the washing machine and dishwasher
near the start of their windows, so the resulting net profile is flat at the
4.7 kW bound. The baseline instead runs the EV charger and water heater through
the evening peak.

![Before/after example](figures/before_after_example.png)

*Figure 5. Before/after example on ToU prices for the golden feasible schedule.*

Figure 6 shows the same comparison for the full household, and Figure 7
summarises the cost and peak savings. The profile stacks the appliance bars,
draws net import after solar and overlays the price; gaps inside an appliance
bar are interruptions.

![ToU load profile](../results/profiles_tou.png)

*Figure 6. Before/after load profile, time-of-use pricing.*

![Savings summary](../results/savings_summary.png)

*Figure 7. Cost and peak before/after for the best found schedule.*

### 6.2 Convergence: separate GA and MA plots

Figures 10 and 11 are the required separate convergence plots. They are built
from the per-generation records kept in memory during the run: best-so-far
objective plus the best/mean population objective per generation for each seed.
Figure 12 compares the two algorithms on the shared evaluation axis.

![GA convergence](../results/convergence_ga.png)

*Figure 10. GA convergence across generations (30 seeds).*

![MA convergence](../results/convergence_ma.png)

*Figure 11. MA convergence across generations (30 seeds).*

![GA vs MA convergence](../results/convergence_compare.png)

*Figure 12. GA versus MA on the shared evaluation budget.*

The MA improves faster at the start because local search immediately polishes
the best individuals. The GA closes much of the gap once it has enough
generations. At budget 2000 the best found objective is 71.869 for both
algorithms, so the difference is in the path, not in the final value.

### 6.3 Parent selection

Table 4 (from `results/analysis.md`) compares tournament, roulette and rank
selection; the same effect is plotted in `results/discussion_parent_selection.png`.

| Budget | Tournament median | Roulette median | Rank median | Holm result |
|---|---|---|---|---|
| 100 | 98.240 | 98.143 | 98.037 | none significant |
| 250 | 93.029 | 92.920 | 89.474 | none significant |
| 1000 | 76.414 | 81.363 | 78.918 | none significant |

Rank selection is best at budget 250 (median 89.474 versus 93.029 for
tournament) but tournament is best at budget 1000. No difference survives Holm
correction. This is expected: with a population of 50 and a small budget, the
selection pressure differences are small compared with seed noise. Tournament
is a reasonable default because it is scale-invariant and does not require the
objective to be positive, which matters here because the objective is a sum of
cost, peak and penalty.

### 6.4 Crossover

Table 5 compares one-point, two-point and uniform crossover.

| Budget | One-point median | Two-point median | Uniform median | Holm result |
|---|---|---|---|---|
| 100 | 98.240 | 97.369 | 98.140 | none significant |
| 250 | 93.029 | 86.900 | 88.173 | none significant |
| 1000 | 76.414 | 75.299 | 73.501 | uniform raw p = 0.033, Holm p = 0.098 |

Uniform crossover is best at budget 1000 by median (73.501 versus 76.414) and
has the lowest standard deviation (6.04), but it does not survive Holm
correction. The likely reason is that genes are only loosely coupled: moving one
start slot changes the load profile locally, and uniform crossover can mix
useful start times without destroying an entire schedule. One-point crossover
preserves blocks of genes, which is useful when whole-appliance chunks must stay
together, but the chunk genes are adjacent only by construction. The default
one-point crossover is therefore a conservative choice, not a proven winner.

### 6.5 Mutation

Table 6 compares random-reset, shift and swap mutation at rate 0.1.

| Budget | Random reset median | Shift median | Swap median | Holm result |
|---|---|---|---|---|
| 100 | 98.240 | 96.766 | 96.290 | none significant |
| 250 | 93.029 | 90.373 | 86.573 | none significant |
| 1000 | 76.414 | 80.695 | 73.913 | swap significant, Holm p = 0.024 |

Swap is the only mutation setting that survives Holm correction (budget 1000).
The interpretation is that random reset is explorative but destroys a good start
slot, while shift is too local and can get stuck in a window corner. Swap
exchanges two start slots, which is a larger but structured move: it preserves
the multiset of starts and can repair a poor assignment without a full reset.
The default random reset is still defensible at small budgets, where broad
exploration matters more.

Mutation rate matters as much as the operator (Table 7). At budget 1000, rate
0.2 has the best median (75.379) and rate 0.01 the worst (81.076); rate 0.4 has
the lowest standard deviation (3.60) but a worse mean. No rate difference
survives Holm correction, so the default 0.1 is a reasonable middle ground: low
enough to preserve good genes, high enough to escape local optima.

| Budget | 0.01 | 0.05 | 0.10 | 0.20 | 0.40 |
|---|---|---|---|---|---|
| 100 | 98.396 | 97.909 | 98.240 | 96.935 | 94.266 |
| 250 | 91.729 | 91.665 | 93.029 | 87.986 | 89.367 |
| 1000 | 81.076 | 78.659 | 76.414 | 75.379 | 80.010 |

### 6.6 Population size

Table 8 compares population sizes 10, 20, 50 and 100.

| Budget | 10 | 20 | 50 | 100 |
|---|---|---|---|---|
| 100 | 96.758 | 91.955 | 98.240 | 97.865 |
| 250 | 95.124 | 82.157 | 93.029 | 90.606 |
| 1000 | 95.100 | 79.001 | 76.414 | 75.483 |

Population 20 is significantly better than 50 at budget 100 (Holm p = 0.028),
and population 10 is significantly worse at budget 1000 (Holm p = 0.0037). The
pattern is a budget effect: small populations get more generations per
evaluation and win when the budget is tiny, but they lose diversity and stagnate
when the budget is larger. Population 100 is best at budget 1000 by mean and by
standard deviation (mean 76.814, std 3.49), which is consistent with the
diversity argument, although the difference is not significant after correction.
The default 50 is a compromise.

### 6.7 Elitism

Table 9 compares elite sizes 0, 1, 2 and 5.

| Budget | 0 | 1 | 2 | 5 |
|---|---|---|---|---|
| 100 | 98.240 | 98.240 | 98.240 | 98.359 |
| 250 | 91.952 | 91.006 | 93.029 | 88.397 |
| 1000 | 81.246 | 76.682 | 76.414 | 74.226 |

Elitism 5 is best at budget 1000 by median (74.226 versus 76.414 for the
default 2), but the difference does not survive Holm correction (raw p = 0.0176,
Holm p = 0.0705). Elitism 0 is worst at budget 1000, which is the expected
effect: without elitism the best schedule can be lost. At budget 100 all
settings are almost identical because the population barely evolves. A larger
elite pool helps when there is enough budget to exploit it, but too many elites
reduce the offspring pool; 2-5 is a sensible range.

### 6.8 Survivor selection

Table 10 compares generational, mu+lambda and steady-state survival.

| Budget | Generational | Mu+lambda | Steady state | Holm result |
|---|---|---|---|---|
| 100 | 98.240 | 98.240 | 98.240 | none significant |
| 250 | 93.029 | 89.866 | 90.018 | none significant |
| 1000 | 76.414 | 78.920 | 78.785 | none significant |

The two non-generational strategies are slightly better at budget 250 and
slightly better in mean at budget 1000 (mean 79.478 for steady state and 80.155
for mu+lambda versus 81.441 for generational), but none survives correction.
Steady state has the lowest standard deviation at budget 1000 (7.44 versus
9.65). The interpretation is that generational replacement is more explorative,
while mu+lambda and steady state preserve good individuals more aggressively;
the difference is small because elitism already protects the best schedules.

### 6.9 Local search: GA versus MA and compute cost

Table 11 compares GA with MA and local-search variants at the three discussion
budgets.

| Budget | GA median | MA median | MA top-k=1 | MA top-k=5 | MA max shift=1 | MA max shift=5 | MA no group shift |
|---|---|---|---|---|---|---|---|
| 100 | 98.240 | 96.685 | 96.685 | 96.685 | 96.435 | 93.175 | 96.685 |
| 250 | 93.029 | 86.116 | 90.501 | 86.116 | 91.535 | 91.258 | 90.543 |
| 1000 | 76.414 | 79.101 | 78.601 | 79.416 | 75.558 | 79.051 | 79.005 |

MA is significantly better than GA at budget 100 (Holm p = 9.59e-05), but not at
budgets 250 or 1000. The local-search variants do not separate cleanly: max
shift 1 is best at budget 1000 by median (75.558), while max shift 5 is best at
budget 100 (93.175). No local-search variant survives correction at budgets 250
or 1000.

The compute-cost story is clearer than the objective story. The MA spends
about 50, 200 and 850 local-search evaluations at budgets 100, 250 and 1000,
i.e. roughly 50%, 80% and 85% of the total budget. The measured local-search
wall time is small in absolute terms (0.0014 s, 0.0058 s and 0.0257 s per run in
this environment), but the evaluation budget is the binding resource: every
local-search evaluation is an offspring that is not evaluated.
This explains why MA wins at tiny budgets (a little polishing goes a long way)
and loses its advantage at larger budgets (the population has little room to
evolve). The result is consistent with the memetic-algorithm literature on
budget allocation [9], [10].

### 6.10 Interruptions and limitations

Interruptions are common. At `W_PEAK = 10`, 58 of 60 sweep runs contain at least
one interruption, the EV charger is split in 41 of 60 runs and the water heater
in 53 of 60. At the 4.7 kW bound, 25 of 26 runs split the water heater but only
12 of 26 split the EV; one bound-reaching schedule has no interruptions. A
mid-range peak weight does not reliably split the EV charge: mean EV
interruptions at `W_PEAK = 5` are close to those at 10 (GA 0.83 vs 0.77, MA
1.27 vs 1.00), so there is no clear mid-range splitting effect.

The main limitations are: the instance is small and deterministic; solar, base
load and the EV/water-heater parameters are hand-set; the best cost is not a
certified optimum; and the statistical comparisons use 30 seeds, so small
effects are hard to resolve after Holm correction. The 4.7 kW peak bound is
certified only as a lower bound from EV-only enumeration, although feasible
full-household schedules reach it.

### 6.11 Summary of factor effects

Table 12 condenses the one-factor study. "Significant" means the difference
survives Holm correction at the stated budget; all other differences are within
seed noise.

| Factor | Main finding (30 seeds) | Practical choice |
|---|---|---|
| Parent selection | No corrected difference; rank best median at budget 250, tournament at 1000 | Keep tournament |
| Crossover | Uniform best median at 1000 (73.50 vs 76.41) but Holm p = 0.098 | Keep one-point; uniform is worth trying |
| Mutation method | Swap best at 1000 (73.91 vs 76.41), Holm p = 0.024 | Swap is the only corrected operator gain |
| Mutation rate | 0.2 best median at 1000 (75.38), 0.4 lowest std (3.60); none significant | Keep 0.1 as a middle ground |
| Population size | 20 better at 100 (Holm p = 0.028); 10 worse at 1000 (p = 0.0037); 100 best mean/std at 1000 | 50 is a compromise; small only for tiny budgets |
| Elitism | 5 best median at 1000 (74.23 vs 76.41) but Holm p = 0.070 | 2-5 |
| Survivor selection | Generational worst mean at 1000; no corrected difference; steady state lowest std (7.44) | Generational is fine; steady state competitive |
| Local search | MA better at 100 (Holm p = 9.6e-05); no difference at 250/1000; LS uses ~85% of budget at 1000 | MA for tiny budgets; GA/MA similar later |

*Table 12. What the one-factor experiments imply for the default configuration.*

## 7. Implementation

The implementation is a small Python package driven by JSON configuration. There
is no database, no external solver and no hidden state: every number in this
report comes from the same in-memory rows that produce the figures and
`results/analysis.md`.

### 7.1 Architecture

| Module | Responsibility |
|---|---|
| `src/constraints.py` | Load appliance and price JSON; define the 24 slots |
| `src/optimization/config.py` | Build jobs, baseline, price vector, solar/base profiles, weights, seeds and experiment grids |
| `src/optimization/evaluator.py` | Frozen fitness, constraints, net/load profiles, savings, `appliance_runs`, evaluation counter |
| `src/optimization/operators.py` | Parent selection, crossover, mutation, clamping and allowed survivor strategies |
| `src/optimization/ga.py` | GA loop, elitism, survivor strategies, history and trace |
| `src/optimization/memetic.py` | MA loop, hill climber, group shift, budget accounting, `ls_*` counters and timing |
| `src/optimization/overrides.py` | Context manager for temporary in-memory instance changes (experiments and GUI) |
| `src/experiments.py` | Benchmark, discussion, sweep and convergence runners; exact Wilcoxon/Holm; figures and `analysis.md` via `run_all` |
| `src/plots.py` | Convergence, profile, discussion, savings and trade-off figures from in-memory rows |
| `src/gui/app.py` | Streamlit GUI with editable appliance table, algorithm controls and compare mode |
| `src/data/collect.py` | Optional REFIT House 2 download/rebuild; not needed for tests, GUI or figures |
| `tests/` | 47 tests covering the model, algorithms, experiments and GUI logic |
| `report/make_figures.py` | Reproducible schematic figures used in this report |

*Table 13. Module responsibilities.*

### 7.2 Requirements traceability

| Project requirement | Implementation | Evidence |
|---|---|---|
| Constraint modelling (power, duration, interruptible cycles, price tiers) | `constraints.py`, `config.py`, `evaluator.py` | Table 1, Section 3.2, golden and violation tests |
| GA with start-time scheduling vector and heavy violation penalty | `ga.py`, `operators.py`, `evaluator.py` | Section 5.2, Figure 10, golden objective |
| MA local search that shifts appliances forward/backward | `memetic.py` | Section 4, Algorithm 1, Figures 11-12 |
| Simulation and before/after load profiles | `experiments.py`, `plots.py` | Figures 6-7, Table 3, `results/profiles_tou.png` |
| Working interface and reproducibility | `gui/app.py`, `experiments.py`, `pytest.ini` | README commands, 47 tests, one-command runner |

*Table 14. Requirement-to-implementation mapping.*

### 7.3 Determinism and verification

A seed fixes the initial population, so GA and MA runs are reproducible.
Wall-clock time is measured for local search but never used to make a search
decision. The evaluator is frozen and pinned by golden tests. When the survivor
and history code was refactored, the full benchmark was rerun and all 1080 rows
matched the previous values cell-for-cell; the only change was the added
`ls_time` column. Figures are built in the same run as the rows, and the GUI
calls the same runners through `overrides()`, so the interactive and batch paths
share one implementation.

The test suite covers the instance and goldens, violation handling, every
operator, deterministic GA/MA runs, local-search counters and group shifts,
override restoration, exact signed-rank and Holm helpers, experiment figure
outputs, GUI compute logic and figure generation. `python -m pytest` runs it,
and `python -m src.experiments all` rebuilds every figure and `analysis.md`.

### 7.4 Interface

```sh
python -m pytest                     # 47 tests
python -m src.experiments all        # all experiments, figures and analysis.md
streamlit run src/gui/app.py         # interactive GUI
```

The GUI exposes algorithm, budget, seed, peak weight, GA/MA
parameters and an editable appliance table, and shows metrics, schedules,
before/after profiles, convergence charts and a GA-vs-MA comparison.

## 8. Conclusion

A start-slot GA and a Lamarckian MA both solve the 24-slot DSM instance. They
reduce cost by 39.6-66.0% and peak import by 52.4%, reaching the certified
4.7 kW household peak floor. The MA is the better choice when the evaluation
budget is very small; at normal budgets the GA catches up because the MA's local
search consumes most of the shared budget. The one-factor study shows that
operator choices matter less than the budget: the clearest effects are swap
mutation and a smaller population at budget 100, and the MA's advantage at
budget 100; most other differences disappear after Holm correction, so the
isolated significant results should be treated as small-study effects rather
than a general tuning claim. The code, the 47-test suite, the figures and the
one-command experiment runner make the results reproducible: `python -m pytest`
for the tests and `python -m src.experiments all` to rebuild every figure and
`analysis.md`.

## References

[1] P. Palensky and D. Dietrich, "Demand side management: Demand response,
intelligent energy systems, and smart loads," *IEEE Transactions on Industrial
Informatics*, vol. 7, no. 3, pp. 381-388, 2011.

[2] M. H. Albadi and E. F. El-Saadany, "A summary of demand response in
electricity markets," *Electric Power Systems Research*, vol. 78, no. 11,
pp. 1989-1996, 2008.

[3] A.-H. Mohsenian-Rad and A. Leon-Garcia, "Optimal residential load control
with price prediction in real-time electricity pricing environments," *IEEE
Transactions on Smart Grid*, vol. 1, no. 2, pp. 120-133, 2010.

[4] J. H. Holland, *Adaptation in Natural and Artificial Systems*. Ann Arbor,
MI: University of Michigan Press, 1975.

[5] D. E. Goldberg, *Genetic Algorithms in Search, Optimization, and Machine
Learning*. Reading, MA: Addison-Wesley, 1989.

[6] L. Davis, Ed., *Handbook of Genetic Algorithms*. New York: Van Nostrand
Reinhold, 1991.

[7] G. Syswerda, "Schedule optimization using genetic algorithms," in
*Handbook of Genetic Algorithms*, L. Davis, Ed. New York: Van Nostrand
Reinhold, 1991, pp. 332-349.

[8] P. Moscato, "On evolution, search, optimization, genetic algorithms and
martial arts: Towards memetic algorithms," Caltech Concurrent Computation
Program, C3P Report 826, 1989.

[9] F. Neri, C. Cotta, and P. Moscato, Eds., *Handbook of Memetic Algorithms*,
Studies in Computational Intelligence, vol. 379. Berlin: Springer, 2012.

[10] W. E. Hart, N. Krasnogor, and J. E. Smith, Eds., *Recent Advances in
Memetic Algorithms*, Studies in Fuzziness and Soft Computing, vol. 166. Berlin:
Springer, 2005.

[11] A. E. Eiben and J. E. Smith, *Introduction to Evolutionary Computing*,
2nd ed. Berlin: Springer, 2015.

[12] K. Deb, *Multi-Objective Optimization Using Evolutionary Algorithms*.
Chichester: Wiley, 2001.

[13] D. Murray, L. Stankovic, and V. Stankovic, "An electrical load measurements
dataset of United Kingdom households from a two-year longitudinal study,"
*Scientific Data*, vol. 4, 160122, 2017.

[14] A. J. Conejo, J. M. Morales, and L. Baringo, "Real-time price-based demand
response management for residential appliances," *IEEE Transactions on Smart
Grid*, vol. 2, no. 4, pp. 643-651, 2011.
