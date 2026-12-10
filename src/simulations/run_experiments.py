"""Experiment runner: compares GA vs MA across price scenarios.

Run from the project root:

    python -m src.simulations.run_experiments

Writes to results/:
    runs.csv                         one row per (scenario, budget, algorithm, seed)
    summary.csv                      mean/std per (scenario, budget, algorithm)
    summary.md                       readable comparison tables
    profiles_<scenario>.png          before/after net-import plot
    report_<scenario>.md             comparative per-scenario report
    convergence_ga_<scenario>.png    GA best/mean/worst per generation
    convergence_ma_<scenario>.png    MA best/mean/worst per generation
    convergence_compare_<scenario>.png  GA vs MA best per generation
    discussion_*                     one-factor-at-a-time experiments
    peak_demo_relaxed_ev.*           clearly labelled illustrative peak demo
"""

import csv
import os
import statistics
from contextlib import contextmanager

from src.optimization import config, evaluator, ga, memetic
from src.simulations import peak_demo, run_discussion_experiments, simulate

SCENARIOS = ("flat", "tou", "spiky")
SCENARIO = "tou"  # kept for backwards compatibility with older callers
BUDGETS = [100, 250, 500, 1000, config.EVALUATION_BUDGET]
RESULTS_DIR = "results"
TOL = 1e-9


@contextmanager
def _scenario(name):
    old = getattr(config, "OPTIMIZE_SCENARIO", "tou")
    config.OPTIMIZE_SCENARIO = name
    try:
        yield
    finally:
        config.OPTIMIZE_SCENARIO = old


def _run_one(algorithm, seed, budget, scenario):
    run = ga.run_ga if algorithm == "GA" else memetic.run_memetic
    with _scenario(scenario):
        out = run(seed, budget)  # each run resets the evaluation counter itself
    res = out["best_result"]
    return {
        "scenario": scenario,
        "budget": budget,
        "algorithm": algorithm,
        "seed": seed,
        "objective": res["objective"],
        "cost": res["cost"],
        "peak": res["peak"],
        "feasible": res["feasible"],
        "evaluations": out["evaluations_used"],
        "chromosome": out["best_chromosome"],
    }


def _run_all():
    rows = []
    for scenario in SCENARIOS:
        for budget in BUDGETS:
            for seed in config.SEEDS:
                rows.append(_run_one("GA", seed, budget, scenario))
                rows.append(_run_one("MA", seed, budget, scenario))
            print(f"{scenario} budget {budget}: done")
    return rows


def _summarize(rows, best_known):
    summary = []
    for scenario in SCENARIOS:
        for budget in BUDGETS:
            for algorithm in ("GA", "MA"):
                sel = [
                    r
                    for r in rows
                    if r["scenario"] == scenario
                    and r["budget"] == budget
                    and r["algorithm"] == algorithm
                ]
                objs = [r["objective"] for r in sel]
                summary.append(
                    {
                        "scenario": scenario,
                        "budget": budget,
                        "algorithm": algorithm,
                        "mean_objective": round(statistics.mean(objs), 4),
                        "std_objective": round(statistics.stdev(objs), 4),
                        "mean_cost": round(statistics.mean(r["cost"] for r in sel), 4),
                        "mean_peak": round(statistics.mean(r["peak"] for r in sel), 4),
                        "reached_best": sum(
                            1 for o in objs if abs(o - best_known[scenario]) <= TOL
                        ),
                        "n_seeds": len(sel),
                    }
                )
    return summary


def _paired(rows):
    """Per scenario and budget: how often MA beat / tied / lost to GA."""
    out = []
    for scenario in SCENARIOS:
        for budget in BUDGETS:
            wins = ties = losses = 0
            for seed in config.SEEDS:
                g = next(
                    r
                    for r in rows
                    if (r["scenario"], r["budget"], r["algorithm"], r["seed"])
                    == (scenario, budget, "GA", seed)
                )
                m = next(
                    r
                    for r in rows
                    if (r["scenario"], r["budget"], r["algorithm"], r["seed"])
                    == (scenario, budget, "MA", seed)
                )
                if m["objective"] < g["objective"] - TOL:
                    wins += 1
                elif abs(m["objective"] - g["objective"]) <= TOL:
                    ties += 1
                else:
                    losses += 1
            out.append(
                {
                    "scenario": scenario,
                    "budget": budget,
                    "ma_better": wins,
                    "tie": ties,
                    "ma_worse": losses,
                }
            )
    return out


def _write_csv(path, fieldnames, data):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)


def _write_markdown(path, baselines, best_known, summary, paired):
    lines = [
        "# GA vs MA comparison",
        "",
        "All numbers in this file were generated by running "
        "`python -m src.simulations.run_experiments` against the final code on "
        "the `audit-fixes` branch.",
        "",
        f"Seeds per cell: {len(config.SEEDS)}. Lower objective is better "
        "(objective = 1.0 * cost + 1.0 * peak + 1000 * violations).",
        "",
    ]
    for scenario in SCENARIOS:
        baseline = baselines[scenario]
        lines += [
            f"## {scenario} pricing",
            "",
            f"Baseline: objective {baseline['objective']:.3f}, "
            f"cost {baseline['cost']:.3f}, peak {baseline['peak']:.3f}. "
            f"Best objective found: {best_known[scenario]:.3f}.",
            "",
            "| Budget | Algorithm | Mean objective | Std | Mean cost | Mean peak | Seeds at best |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in summary:
            if row["scenario"] != scenario:
                continue
            lines.append(
                f"| {row['budget']} | {row['algorithm']} | "
                f"{row['mean_objective']:.3f} | {row['std_objective']:.3f} | "
                f"{row['mean_cost']:.3f} | {row['mean_peak']:.3f} | "
                f"{row['reached_best']}/{row['n_seeds']} |"
            )
        lines += [
            "",
            "| Budget | MA better | Tie | MA worse |",
            "|---|---|---|---|",
        ]
        for row in paired:
            if row["scenario"] != scenario:
                continue
            lines.append(
                f"| {row['budget']} | {row['ma_better']} | {row['tie']} | "
                f"{row['ma_worse']} |"
            )
        lines.append("")

    lines += [
        "## Peak note",
        "",
        "On the frozen instance the net peak is invariant at 7.5 kW because the "
        "7 kW EV charger must occupy four slots in 0..8 where solar is zero or "
        "weak. The separately labelled illustrative relaxed-EV-window demo in "
        "`results/peak_demo_relaxed_ev.md` shows peak shaving on a non-frozen, "
        "experiment-only profile; it is not a result for the frozen instance.",
        "",
    ]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def _save_scenario_outputs(rows, scenario):
    full = [
        r
        for r in rows
        if r["scenario"] == scenario and r["budget"] == config.EVALUATION_BUDGET
    ]
    best = min(full, key=lambda r: r["objective"])
    print(
        f"best {scenario} chromosome ({best['algorithm']}, seed {best['seed']}): "
        f"{best['chromosome']}"
    )
    print("plot:", simulate.plot_profiles(best["chromosome"], scenario=scenario))
    print("report:", simulate.save_report(best["chromosome"], scenario=scenario))

    histories = {}
    for algorithm, run in (("GA", ga.run_ga), ("MA", memetic.run_memetic)):
        candidates = [r for r in full if r["algorithm"] == algorithm]
        best_row = min(candidates, key=lambda r: r["objective"])
        with _scenario(scenario):
            out = run(
                best_row["seed"],
                config.EVALUATION_BUDGET,
                record_history=True,
            )
        histories[algorithm] = out["history"]
        print(
            f"convergence {scenario} {algorithm}:",
            simulate.plot_history(
                out["history"], algorithm=algorithm, scenario=scenario
            ),
        )
    print(
        f"convergence {scenario} compare:",
        simulate.plot_history_comparison(
            histories["GA"], histories["MA"], scenario=scenario
        ),
    )


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    baselines = {
        scenario: evaluator.evaluate(
            evaluator.baseline_chromosome(), scenario=scenario
        )
        for scenario in SCENARIOS
    }
    rows = _run_all()
    best_known = {
        scenario: min(
            r["objective"] for r in rows if r["scenario"] == scenario
        )
        for scenario in SCENARIOS
    }
    summary = _summarize(rows, best_known)
    paired = _paired(rows)

    _write_csv(
        os.path.join(RESULTS_DIR, "runs.csv"),
        [
            "scenario",
            "budget",
            "algorithm",
            "seed",
            "objective",
            "cost",
            "peak",
            "feasible",
            "evaluations",
            "chromosome",
        ],
        rows,
    )
    _write_csv(
        os.path.join(RESULTS_DIR, "summary.csv"),
        [
            "scenario",
            "budget",
            "algorithm",
            "mean_objective",
            "std_objective",
            "mean_cost",
            "mean_peak",
            "reached_best",
            "n_seeds",
        ],
        summary,
    )
    _write_markdown(
        os.path.join(RESULTS_DIR, "summary.md"),
        baselines,
        best_known,
        summary,
        paired,
    )

    for scenario in SCENARIOS:
        _save_scenario_outputs(rows, scenario)

    run_discussion_experiments.run_all(
        budget=run_discussion_experiments.BUDGET,
        seeds=config.SEEDS,
        results_dir=RESULTS_DIR,
    )
    demo = peak_demo.write_demo_outputs(results_dir=RESULTS_DIR)
    print("peak demo report:", demo["report"])
    print("peak demo plot:", demo["plot"])

    print(f"Summary written to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
