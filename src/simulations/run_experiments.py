"""Experiment runner: compares GA vs MA on the same seeds and budgets.

Run from the project root:
    python -m src.simulations.run_experiments

Writes to results/:
    runs.csv      one row per (budget, algorithm, seed)
    summary.csv   mean/std per (budget, algorithm)
    summary.md    readable comparison tables
and, once simulate.py is implemented, the before/after plot and report.
"""

import csv
import os
import statistics

from src.optimization import config, evaluator, ga, memetic
from src.simulations import simulate

SCENARIO = "tou"
BUDGETS = [100, 250, 500, 1000, config.EVALUATION_BUDGET]
RESULTS_DIR = "results"
TOL = 1e-9


def _run_one(algorithm, seed, budget):
    run = ga.run_ga if algorithm == "GA" else memetic.run_memetic
    out = run(seed, budget)  # each run resets the evaluation counter itself
    res = out["best_result"]
    return {
        "budget": budget,
        "algorithm": algorithm,
        "seed": seed,
        "objective": res["objective"],
        "cost": res["cost"],
        "peak": res["peak"],
        "chromosome": out["best_chromosome"],
    }


def _run_all():
    rows = []
    for budget in BUDGETS:
        for seed in config.SEEDS:
            rows.append(_run_one("GA", seed, budget))
            rows.append(_run_one("MA", seed, budget))
        print(f"budget {budget}: done")
    return rows


def _summarize(rows, best_known):
    summary = []
    for budget in BUDGETS:
        for algorithm in ("GA", "MA"):
            sel = [r for r in rows if r["budget"] == budget and r["algorithm"] == algorithm]
            objs = [r["objective"] for r in sel]
            summary.append({
                "budget": budget,
                "algorithm": algorithm,
                "mean_objective": round(statistics.mean(objs), 4),
                "std_objective": round(statistics.stdev(objs), 4),
                "mean_cost": round(statistics.mean(r["cost"] for r in sel), 4),
                "mean_peak": round(statistics.mean(r["peak"] for r in sel), 4),
                "reached_best": sum(1 for o in objs if abs(o - best_known) <= TOL),
                "n_seeds": len(sel),
            })
    return summary


def _paired(rows):
    """Per budget: on how many seeds MA beat / tied / lost to GA."""
    out = []
    for budget in BUDGETS:
        wins = ties = losses = 0
        for seed in config.SEEDS:
            g = next(r for r in rows if (r["budget"], r["algorithm"], r["seed"]) == (budget, "GA", seed))
            m = next(r for r in rows if (r["budget"], r["algorithm"], r["seed"]) == (budget, "MA", seed))
            if m["objective"] < g["objective"] - TOL:
                wins += 1
            elif abs(m["objective"] - g["objective"]) <= TOL:
                ties += 1
            else:
                losses += 1
        out.append({"budget": budget, "ma_better": wins, "tie": ties, "ma_worse": losses})
    return out


def _write_csv(path, fieldnames, data):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)


def _write_markdown(path, baseline, best_known, summary, paired):
    lines = [
        "# GA vs MA comparison",
        "",
        f"Price scenario: `{SCENARIO}`. Seeds per cell: {len(config.SEEDS)}. "
        f"Lower objective is better (objective = cost + peak + penalty).",
        "",
        f"Baseline schedule: objective {baseline['objective']:.3f}, "
        f"cost {baseline['cost']:.3f}, peak {baseline['peak']:.3f}.",
        f"Best objective found in any run: {best_known:.3f}.",
        "",
        "## Mean results per budget",
        "",
        "| Budget | Algorithm | Mean objective | Std | Mean cost | Mean peak | Seeds at best |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in summary:
        lines.append(
            f"| {s['budget']} | {s['algorithm']} | {s['mean_objective']:.3f} | "
            f"{s['std_objective']:.3f} | {s['mean_cost']:.3f} | {s['mean_peak']:.3f} | "
            f"{s['reached_best']}/{s['n_seeds']} |"
        )
    lines += [
        "",
        "## MA vs GA on the same seed",
        "",
        "| Budget | MA better | Tie | MA worse |",
        "|---|---|---|---|",
    ]
    for p in paired:
        lines.append(f"| {p['budget']} | {p['ma_better']} | {p['tie']} | {p['ma_worse']} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    baseline = evaluator.evaluate(evaluator.baseline_chromosome(), scenario=SCENARIO)
    rows = _run_all()
    best_known = min(r["objective"] for r in rows)
    summary = _summarize(rows, best_known)
    paired = _paired(rows)

    _write_csv(
        os.path.join(RESULTS_DIR, "runs.csv"),
        ["budget", "algorithm", "seed", "objective", "cost", "peak", "chromosome"],
        rows,
    )
    _write_csv(
        os.path.join(RESULTS_DIR, "summary.csv"),
        ["budget", "algorithm", "mean_objective", "std_objective",
         "mean_cost", "mean_peak", "reached_best", "n_seeds"],
        summary,
    )
    _write_markdown(
        os.path.join(RESULTS_DIR, "summary.md"), baseline, best_known, summary, paired
    )

    # Final deliverables use the best chromosome found at the full budget.
    full = [r for r in rows if r["budget"] == config.EVALUATION_BUDGET]
    best = min(full, key=lambda r: r["objective"])
    print(f"best chromosome ({best['algorithm']}, seed {best['seed']}): {best['chromosome']}")
    try:
        print("plot:", simulate.plot_profiles(best["chromosome"], scenario=SCENARIO))
        print("report:", simulate.save_report(best["chromosome"], scenario=SCENARIO))
    except NotImplementedError as e:
        print(f"Skipped plot/report (simulate.py not finished yet): {e}")

    # Convergence plots need per-generation history; re-run the best run of
    # each algorithm at the full budget (same seed -> identical result).
    histories = {}
    for algorithm, run in (("GA", ga.run_ga), ("MA", memetic.run_memetic)):
        candidates = [r for r in full if r["algorithm"] == algorithm]
        best_row = min(candidates, key=lambda r: r["objective"])
        out = run(best_row["seed"], config.EVALUATION_BUDGET, record_history=True)
        histories[algorithm] = out["history"]
        print(
            f"convergence {algorithm}:",
            simulate.plot_history(
                out["history"], algorithm=algorithm, scenario=SCENARIO
            ),
        )
    print(
        "convergence compare:",
        simulate.plot_history_comparison(
            histories["GA"], histories["MA"], scenario=SCENARIO
        ),
    )

    print(f"Summary written to {RESULTS_DIR}/")


if __name__ == "__main__":
    main()
if __name__ == "__main__":
    main()
